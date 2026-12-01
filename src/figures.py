"""보고서용 그래프(PNG)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import NullFormatter, PercentFormatter

from .language import GROUP_NAMES_KO

COLOR = {"US": "#2a78d6", "CA": "#eb6834"}      # 나라별 고정 색 (A=미국 행태, B=캐나다 행태도 같은 색)
NAME = {"US": "미국", "CA": "캐나다"}
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR",
                "Noto Sans KR", "UnDotum", "Gulim"]


def set_korean_font():
    """설치된 한글 폰트 중 첫 번째를 그래프 기본 폰트로 지정하고, 그래프 기본 모양을 정한다.
    반환: 사용한 폰트 이름 (없으면 None)"""
    installed = set()
    for f in font_manager.fontManager.ttflist:
        installed.add(f.name)

    font = None
    for name in KOREAN_FONTS:
        if name in installed:
            font = name
            break

    if font is not None:
        plt.rcParams["font.family"] = font
    else:
        print("  [경고] 한글 폰트를 찾지 못했습니다. 그래프의 한글이 깨질 수 있습니다 "
              "(Linux: sudo apt install fonts-nanum).")

    # 그래프 기본 모양
    plt.rcParams.update({
        "axes.unicode_minus": False, "font.size": 12, "axes.titlesize": 15,
        "axes.titleweight": "bold", "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
        "legend.frameon": False,
    })
    return font


def percent_axis(axis):
    """축 눈금을 0.1 → 10% 처럼 퍼센트로 표시한다. axis: ax.yaxis 또는 ax.xaxis"""
    axis.set_major_formatter(PercentFormatter(1.0, decimals=None))


def fig_daily_new_entries(daily, path):
    """그림 1: 날짜별 신규 진입 수 (전날 목록이 없는 날은 빈칸)."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for cc in ["CA", "US"]:
        d = daily[cc].copy()
        d.loc[d["after_gap"], "new_entries"] = np.nan          # 전날 목록이 없는 날은 그리지 않음
        ax.plot(d["trending_date"], d["new_entries"], color=COLOR[cc], lw=2, label=NAME[cc])
        mean = d["new_entries"].mean()
        ax.axhline(mean, color=COLOR[cc], lw=1, ls="--")        # 평균선
        # 그래프 오른쪽 바깥에 평균 값 적기
        ax.text(1.01, mean, f"{NAME[cc]}\n평균 {mean:.0f}개", transform=ax.get_yaxis_transform(),
                color=TEXT, fontsize=11, va="center", ha="left")
    ax.set_ylim(0, 200)
    ax.set_ylabel("전날 목록에 없던 영상 수 (개/일)")
    ax.set_title("하루 신규 진입: 캐나다는 미국의 약 4배")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.subplots_adjust(right=0.89)   # 오른쪽 평균 라벨 자리
    fig.savefig(path)
    plt.close(fig)


def fig_foreign_by_bin(by_bin, path):
    """그림 2: 트렌딩 일수 구간별 외국어 비중 (막대 위의 선은 95% 신뢰구간)."""
    labels = list(by_bin["days_bin"].unique())      # 구간 이름 (순서 유지)
    x = np.arange(len(labels))                      # 막대 묶음의 x 위치 0, 1, 2, ...
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, cc in enumerate(["US", "CA"]):           # i = 0(미국), 1(캐나다)
        d = by_bin[by_bin["country"] == cc].set_index("days_bin").reindex(labels)
        y = d["foreign_share"].to_numpy()
        # 오차 막대: [아래로 얼마나, 위로 얼마나]
        err = np.vstack([y - d["ci_low"].to_numpy(), d["ci_high"].to_numpy() - y])
        pos = x + (i - 0.5) * width                 # 미국은 왼쪽, 캐나다는 오른쪽으로 비켜 그림
        ax.bar(pos, y, width * 0.92, color=COLOR[cc], label=NAME[cc])
        ax.errorbar(pos, y, yerr=err, fmt="none", ecolor=MUTED, elinewidth=1, capsize=3)
        for j in range(len(labels)):                # 막대 위에 값 적기
            if np.isnan(y[j]):
                ax.text(pos[j], 0.004, "없음", ha="center", fontsize=10, color=MUTED)
            else:
                ax.text(pos[j], y[j] + 0.008, f"{y[j]:.1%}", ha="center", fontsize=10, color=TEXT)
    ax.set_xticks(x, labels)
    ax.set_xlabel("트렌딩 일수 (목록에 머문 날 수)")
    ax.set_ylabel("외국어 제목 영상 비중")
    percent_axis(ax.yaxis)
    ax.set_title("같은 트렌딩 일수끼리 비교해도 캐나다의 외국어 비중이 훨씬 높다")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_simulator(sim, curve, path, basis="videos"):
    """그림 3: 목록 구조 시뮬레이터 — 신규 자리 N에 따른 기대 외국어 비중.
    sim: simulate.make_simulator()의 결과,  basis: "videos" 또는 "rows" """
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(curve["N"], curve[f"A_{basis}"], color=COLOR["US"], lw=2.2,
            label="A: 구조만 변경 (미국 시청 행태 유지)")
    ax.plot(curve["N"], curve[f"B_{basis}"], color=COLOR["CA"], lw=2.2,
            label="B: 구조 + 시청 행태 변경 (캐나다 행태)")

    # 실제 두 나라 위치에 점 찍기
    for cc in ["US", "CA"]:
        obs = sim["observed"][cc]
        ax.scatter([obs["N"]], [obs[basis]], s=90, color=COLOR[cc], edgecolor="white",
                   linewidth=2, zorder=5)
        if cc == "CA":
            offset = (8, 8)
        else:
            offset = (8, 14)
        ax.annotate(f"실제 {NAME[cc]}\nN=약 {obs['N']:.0f}, {obs[basis]:.1%}", (obs["N"], obs[basis]),
                    xytext=offset, textcoords="offset points", fontsize=11, color=TEXT)
    for cc in ["US", "CA"]:
        ax.axvline(sim["observed"][cc]["N"], color=GRID, lw=1.2, zorder=0)

    ax.set_xlabel("하루 신규 진입 자리 N (목록 크기 200 고정)")
    if basis == "videos":
        ax.set_ylabel("기대 외국어 비중 (고유 영상)")
    else:
        ax.set_ylabel("기대 외국어 비중 (하루 목록)")
    percent_axis(ax.yaxis)
    top = max(curve[f"B_{basis}"].max(), sim["observed"]["CA"][basis])
    ax.set_ylim(0, top * 1.15)
    ax.set_title("신규 자리만 늘려도 미국의 외국어 비중은 오르지 않는다")
    ax.legend(loc="upper left")
    fig.text(0.01, 0.01, "※ 유튜브 알고리즘 재현이 아니라 실제 데이터 비율을 바탕으로 한 가정 시나리오",
             fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_representation(rep, path, col="index_all"):
    """그림 4: 언어 그룹별 대표성 지수 (로그 축, 1 = 인구 비중만큼).
    col: "index_all"(전체 인구 기준) 또는 "index_lep"(영어가 서툰 인구 기준)"""
    countries = []
    for cc in ["US", "CA"]:
        if cc in set(rep["country"]):
            countries.append(cc)

    fig, axes = plt.subplots(1, len(countries), figsize=(6.2 * len(countries), 6.2), sharey=True)
    axes = np.atleast_1d(axes)

    groups = [] # 영어를 뺀 언어 그룹들
    for g in rep["language_group"].unique():
        if g != "English":
            groups.append(g)
    y_labels = []
    for g in groups:
        y_labels.append(GROUP_NAMES_KO.get(g, g))

    floor = 0.003
    for ax, cc in zip(axes, countries):
        d = rep[rep["country"] == cc].set_index("language_group").reindex(groups)
        values = d[col].to_numpy(dtype=float)
        counts = d["n_videos"].to_numpy()
        y = np.arange(len(groups))

        shown = []
        for val in values:
            if np.isnan(val):
                shown.append(np.nan)
            else:
                shown.append(max(val, floor))
        ax.barh(y, shown, color=COLOR[cc], height=0.62, left=0)
        ax.set_xscale("log")
        ax.set_xlim(floor, 60)
        ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.axvline(1, color=TEXT, lw=1.2, ls="--")          # 지수 1 기준선

        # 막대 오른쪽에 값 적기
        for i in range(len(groups)):
            val = values[i]
            if np.isnan(val):
                text = "해당 없음"
            elif val == 0:
                text = "0 (영상 0개)"
            else:
                text = f"{val:.2f}  ({counts[i]}개)"
            if np.isnan(val) or val <= 0:
                x_pos = floor
            else:
                x_pos = max(val, floor)
            ax.text(x_pos * 1.15, y[i], text, va="center", fontsize=10, color=TEXT)

        ax.set_yticks(y, y_labels)
        ax.invert_yaxis()                 # 첫 그룹이 맨 위에 오도록
        ax.set_title(NAME[cc], color=TEXT)
        ax.grid(axis="y", visible=False)

    if col == "index_all":
        basis = "5세 이상 전체 인구"
    else:
        basis = "영어(CA: 영어·불어)가 서툰 인구"
    fig.suptitle(f"언어 그룹별 대표성 지수 (기준: {basis})", fontsize=15, fontweight="bold")
    fig.supxlabel("대표성 지수 (로그 축, 점선 = 1) — 1보다 크면 인구 비중보다 많이 오름 / 괄호는 영상 수",
                  fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_ca_composition(comp, path, top=12):
    """그림 5: 캐나다 외국어 영상의 언어 구성 (불어 vs 이민자 언어). 상위 top개 언어만 그린다."""
    d = comp.head(top).iloc[::-1]       # 상위 top개를 뒤집음 (가로 막대는 아래부터 그려지므로)
    n_other = comp.iloc[top:]["n_videos"].sum()     # 그리지 않은 나머지 언어의 영상 수

    colors = []
    for lang in d["title_lang"]:
        if lang == "fr":
            colors.append(COLOR["US"])  # 공용어(불어)는 파랑
        else:
            colors.append(COLOR["CA"])  # 나머지는 주황

    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.barh(d["language_ko"], d["share_of_foreign"], color=colors, height=0.66)
    shares = d["share_of_foreign"].to_numpy()
    counts = d["n_videos"].to_numpy()
    for i in range(len(d)):
        ax.text(shares[i] + 0.004, i, f"{shares[i]:.1%} ({counts[i]}개)", va="center",
                fontsize=10, color=TEXT)
    percent_axis(ax.xaxis)

    fr = comp.loc[comp["title_lang"] == "fr", "share_of_foreign"].sum()
    ax.set_xlabel("캐나다 외국어 제목 영상 중 비중")
    ax.set_title(f"캐나다의 외국어 영상: 공용어 불어 {fr:.0%}, 이민자 언어 {1 - fr:.0%}")
    ax.grid(axis="y", visible=False)
    ax.text(0.99, 0.02, f"파랑 = 공용어(불어), 주황 = 이민자·기타 언어 / 그 밖의 언어 {n_other}개",
            transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_period(period, path):
    """그림 6: 기간 안정성 — 첫 진입 월별 평균 트렌딩 일수와 외국어 비중 (그래프 두 개)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    left = axes[0]
    right = axes[1]
    for cc in ["US", "CA"]:
        # 2018-06은 기간 끝에서 잘린 달이라 제외
        d = period[(period["country"] == cc) & (period["first_month"] < "2018-06")]
        left.plot(d["first_month"], d["mean_trending_days"], "-o", color=COLOR[cc], lw=2, ms=7, label=NAME[cc])
        right.plot(d["first_month"], d["foreign_share"], "-o", color=COLOR[cc], lw=2, ms=7, label=NAME[cc])
    left.set_title("첫 진입 월별 평균 트렌딩 일수")
    right.set_title("첫 진입 월별 외국어 비중")
    percent_axis(right.yaxis)
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
    fig.text(0.01, 0.01, "※ 2018-06은 기간 끝에서 잘려 제외", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def make_all(res, folder):
    """모든 그래프를 folder에 저장한다. res: run_all.run_pipeline()의 결과"""
    folder.mkdir(parents=True, exist_ok=True)
    font = set_korean_font()
    sim = res["simulator"]
    curve = res["sim_curve"]
    fig_daily_new_entries(res["daily"], folder / "fig1_daily_new_entries.png")
    fig_foreign_by_bin(res["hyp"]["by_bin"], folder / "fig2_foreign_by_bin.png")
    fig_simulator(sim, curve, folder / "fig3_simulator.png", "videos")
    fig_simulator(sim, curve, folder / "fig3b_simulator_rows.png", "rows")
    fig_representation(res["rep"], folder / "fig4_representation_all.png", "index_all")
    fig_representation(res["rep"], folder / "fig4b_representation_lep.png", "index_lep")
    fig_ca_composition(res["hyp"]["ca_composition"], folder / "fig5_ca_composition.png")
    fig_period(res["hyp"]["period"], folder / "fig6_period_stability.png")
    print(f"[그래프] figures/ 에 8개 PNG 저장 (한글 폰트: {font})")
