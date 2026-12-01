"""results/summary.md 작성. 모든 수치는 분석 결과에서 직접 가져온다.

write_summary()가 섹션별 함수를 차례로 불러서 줄(문자열) 리스트를 모은 뒤 파일로 저장한다.
"""
import pandas as pd

from .language import GROUP_NAMES_KO, lang_display_name
from .simulate import DISCLAIMER

# 예비 분석(문자 체계 기준) 수치
PRELIM = {
    "nonlatin_CA": 0.104, "nonlatin_US": 0.009,
    "new_CA": 119, "new_US": 30, "overlap_CA": 0.41, "overlap_US": 0.84,
    "oneday_foreign_CA": 0.139, "oneday_foreign_US": 0.004,
}

# 시뮬레이터 분해표의 값 컬럼 이름
COL_VIDEOS = "외국어 비중(고유 영상 기준)"
COL_ROWS = "외국어 비중(하루 목록 기준)"

# 언어 그룹 이름 (대표성 지수 표에서 사용)
SPANISH = "Spanish"
KOREAN = "Korean"
CHINESE = "Chinese (incl. Mandarin, Cantonese)"
ARABIC = "Arabic"
FRENCH = "French, Haitian, or Cajun"


def pct(x, digits=1):
    """비율을 퍼센트 글자로.  예) pct(0.1234) → '12.3%',  pct(0.1234, 0) → '12%'"""
    return f"{x * 100:.{digits}f}%"


# ======================================================================
# 핵심 수치 계산
# ======================================================================
def key_numbers(res):
    """여러 섹션에서 같이 쓰는 핵심 수치와 가설 판단을 사전으로 모은다."""
    s = res["hyp"]["structure"].set_index("country")      # 행: US, CA
    us = res["videos"]["US"]
    ca = res["videos"]["CA"]
    n = {}

    # ---------------- 가설 1: 목록 구조
    n["ratio_new"] = s.loc["CA", "mean_new_entries"] / s.loc["US", "mean_new_entries"]
    n["ca_short"] = ca.loc[ca["trending_days"] == 1, "is_foreign"].mean()   # 1일 영상의 외국어 비중
    n["ca_long"] = ca.loc[ca["trending_days"] >= 5, "is_foreign"].mean()    # 5일+ 영상의 외국어 비중
    n["us_short"] = us.loc[us["trending_days"] == 1, "is_foreign"].mean()
    n["us_long"] = us.loc[us["trending_days"] >= 5, "is_foreign"].mean()
    structure_ok = n["ratio_new"] >= 3               # 캐나다 신규 자리가 3배 이상
    short_ok = n["us_short"] > n["us_long"]          # 미국 외국어 영상이 짧게 머묾
    if structure_ok and short_ok:
        n["h1"] = "지지"
    elif structure_ok:
        n["h1"] = "부분 지지"
    else:
        n["h1"] = "기각"

    # ---------------- 가설 2: 같은 트렌딩 일수 구간끼리 CA ÷ US
    by_bin = res["hyp"]["by_bin"]
    ratios = []
    for b in by_bin["days_bin"].unique():
        us_share = bin_row(by_bin, "US", b)["foreign_share"]
        ca_share = bin_row(by_bin, "CA", b)["foreign_share"]
        if pd.notna(us_share) and pd.notna(ca_share) and us_share > 0:
            ratios.append(ca_share / us_share)
    n["ratio_min"] = min(ratios)
    n["ratio_max"] = max(ratios)
    if n["ratio_min"] > 2:
        n["h2"] = "지지"
    elif n["ratio_min"] > 1:
        n["h2"] = "부분 지지"
    else:
        n["h2"] = "기각"

    # ---------------- 가설 3: 캐나다 외국어 영상 중 불어 비중
    comp = res["hyp"]["ca_composition"]
    n["fr_share"] = float(comp.loc[comp["title_lang"] == "fr", "share_of_foreign"].sum())
    if n["fr_share"] < 0.5:
        n["h3"] = "지지"
    else:
        n["h3"] = "기각"

    # ---------------- 시뮬레이터 분해표
    dec = res["sim_decomposition"].set_index("항목")
    n["a_us"] = dec.loc["A: 미국 행태, N=US", COL_VIDEOS]
    n["a_ca"] = dec.loc["A: 미국 행태, N=CA", COL_VIDEOS]
    n["b_us"] = dec.loc["B: 캐나다 행태, N=US", COL_VIDEOS]
    n["b_ca"] = dec.loc["B: 캐나다 행태, N=CA", COL_VIDEOS]
    n["expl"] = dec.loc["구조로 설명되는 비율", COL_VIDEOS]
    n["expl_rows"] = dec.loc["구조로 설명되는 비율", COL_ROWS]
    return n


def bin_row(by_bin, country, days_bin):
    """by_bin 표에서 (나라, 구간)에 해당하는 한 행."""
    rows = by_bin[(by_bin["country"] == country) & (by_bin["days_bin"] == days_bin)]
    return rows.iloc[0]


def rep_table(rep, country):
    """대표성 지수 표에서 한 나라 부분만, 언어 그룹 이름으로 찾을 수 있게."""
    return rep[rep["country"] == country].set_index("language_group")


# ======================================================================
# 섹션별 내용 (각 함수는 줄 리스트를 돌려준다)
# ======================================================================
def section_header(res):
    s = res["hyp"]["structure"].set_index("country")
    us_rows = len(res["clean"]["US"])
    ca_rows = len(res["clean"]["CA"])
    us_videos = len(res["videos"]["US"])
    ca_videos = len(res["videos"]["CA"])
    lines = []
    lines.append("# 분석 결과 요약 (자동 생성: `python run_all.py`)\n")
    lines.append("주제: 같은 영어권인데, 왜 미국 유튜브 인기 급상승에는 캐나다와 달리 외국어 영상이 거의 오르지 않는가?\n")
    lines.append("- 데이터: Kaggle Trending YouTube Video Statistics (2017-11-14 ~ 2018-06-14, 205일 수집, 공통 결측 8일)")
    lines.append(f"- 정제 후: US {us_rows:,}행 / 고유 영상 {us_videos:,}개, CA {ca_rows:,}행 / 고유 영상 {ca_videos:,}개")
    lines.append("- 외국어 = 제목 언어가 영어가 아닌 영상 (CA는 공용어인 불어 포함; 불어 제외 결과는 `results/by_bin_nonofficial.csv`)")
    lines.append(f"- 판별 불가(짧은 제목 등): US {pct(s.loc['US', 'unknown_share_videos'])}, "
                 f"CA {pct(s.loc['CA', 'unknown_share_videos'])} — 외국어로 세지 않음\n")
    return lines


def section_overview(res, n):
    s = res["hyp"]["structure"].set_index("country")
    sim = res["simulator"]
    rep = res["rep"]
    us_new = s.loc["US", "mean_new_entries"]
    ca_new = s.loc["CA", "mean_new_entries"]
    us_overlap = s.loc["US", "mean_overlap_prev"]
    ca_overlap = s.loc["CA", "mean_overlap_prev"]
    us_n = sim["observed"]["US"]["N"]
    ca_n = sim["observed"]["CA"]["N"]

    lines = []
    lines.append("## 한눈에 보는 결과\n")
    lines.append("| 구분 | 핵심 수치 | 판단 |")
    lines.append("|---|---|---|")
    lines.append(f"| 가설 1 (목록 구조) | 하루 신규 진입 US {us_new:.1f} vs CA {ca_new:.1f}개 (CA가 {n['ratio_new']:.1f}배), "
                 f"전날 목록과 겹침 US {us_overlap:.2f} vs CA {ca_overlap:.2f}. "
                 f"단, US 외국어 영상은 짧게 머물지 않음 (1일 {pct(n['us_short'])} vs 5일+ {pct(n['us_long'])}) | **{n['h1']}** |")
    lines.append(f"| 가설 2 (구조 외 요인) | 같은 트렌딩 일수 구간끼리 비교해도 CA/US 외국어 비중 비율 "
                 f"{n['ratio_min']:.1f}~{n['ratio_max']:.1f}배 | **{n['h2']}** |")
    lines.append(f"| 가설 3 (언어 구성) | CA 외국어 영상 중 불어 {pct(n['fr_share'])}, 이민자·기타 언어 {pct(1 - n['fr_share'])} "
                 f"(중국어·아랍어·한국어·타밀어 순) | **{n['h3']}** |")
    lines.append(f"| 시뮬레이터 | 미국 행태 유지 시 N을 {us_n:.0f}→{ca_n:.0f}로 늘려도 {pct(n['a_us'])}→{pct(n['a_ca'])}; "
                 f"두 나라 차이 중 구조로 설명되는 비율 {pct(n['expl'], 0)} (하루 목록 기준 {pct(n['expl_rows'], 0)}) "
                 "| 구조는 일부만 설명 |")

    us_rep = rep_table(rep, "US")
    lines.append(f"| 대표성 지수 (US) | 스페인어 {us_rep.loc[SPANISH, 'index_all']:.3f}, "
                 f"중국어 {us_rep.loc[CHINESE, 'index_all']:.2f}, 한국어 {us_rep.loc[KOREAN, 'index_all']:.2f} "
                 "(1 = 인구 비중만큼) | 한국어만 과대 대표 |")
    if "CA" in set(rep["country"]):
        ca_rep = rep_table(rep, "CA")
        lines.append(f"| 대표성 지수 (CA) | 한국어 {ca_rep.loc[KOREAN, 'index_all']:.2f}, "
                     f"아랍어 {ca_rep.loc[ARABIC, 'index_all']:.2f}, 중국어 {ca_rep.loc[CHINESE, 'index_all']:.2f}, "
                     f"불어 {ca_rep.loc[FRENCH, 'index_all']:.2f}, 스페인어 {ca_rep.loc[SPANISH, 'index_all']:.2f} "
                     "| 동아시아·아랍어 과대, 불어 과소 |")
    lines.append("")
    return lines


def section_hypothesis1(res, n):
    s = res["hyp"]["structure"].set_index("country")
    lines = []
    lines.append("## 가설 1: 목록 구조\n")
    lines.append("| 지표 | 미국 | 캐나다 |")
    lines.append("|---|---:|---:|")
    # (표에 쓸 이름, 컬럼 이름, 숫자 형식)
    table_rows = [
        ("하루 평균 목록 크기", "mean_list_size", "{:.1f}"),
        ("하루 신규 진입(전날 목록에 없던 영상)", "mean_new_entries", "{:.1f}"),
        ("하루 첫 진입(처음 트렌딩에 오른 영상)", "mean_first_entries", "{:.1f}"),
        ("전날 목록과 겹치는 비율", "mean_overlap_prev", "{:.2f}"),
        ("고유 영상 수", "unique_videos", "{:,.0f}"),
        ("평균 트렌딩 일수", "mean_trending_days", "{:.2f}"),
        ("1일만 머문 영상 비율", "share_one_day_videos", "pct"),
    ]
    for name, col, fmt in table_rows:
        if fmt == "pct":
            us_text = pct(s.loc["US", col])
            ca_text = pct(s.loc["CA", col])
        else:
            us_text = fmt.format(s.loc["US", col])
            ca_text = fmt.format(s.loc["CA", col])
        lines.append(f"| {name} | {us_text} | {ca_text} |")

    lines.append(f"\n- 신규 진입은 전날 목록이 있는 {int(s.loc['US', 'days_with_prev'])}일만 평균 (첫날과 결측 직후 날 제외).")

    # 이상치: 신규 진입은 많은데 처음 오른 영상은 적은 날 (재진입이 몰린 날)
    us_daily = res["daily"]["US"]
    odd = us_daily[(us_daily["new_entries"] - us_daily["first_entries"]) > 50]
    if len(odd) > 0:
        odd_dates = []
        odd_new = []
        odd_first = []
        for _, row in odd.iterrows():
            odd_dates.append(row["trending_date"].strftime("%Y-%m-%d"))
            odd_new.append(str(int(row["new_entries"])))
            odd_first.append(str(int(row["first_entries"])))
        lines.append(f"- 이상치: 미국 {', '.join(odd_dates)}에는 신규 진입이 "
                     f"{', '.join(odd_new)}개로 튀지만 처음 오른 영상은 "
                     f"{', '.join(odd_first)}개뿐이다(재진입 위주, 목록 크기도 비정상). 수집 오류로 보이며, "
                     f"'첫 진입' 기준 평균({s.loc['US', 'mean_first_entries']:.1f}개)으로 봐도 결론은 같다.")

    lines.append(f"- 구조 부분은 지지: 캐나다의 하루 신규 자리는 미국의 {n['ratio_new']:.1f}배 "
                 f"(미국은 캐나다의 약 1/{n['ratio_new']:.0f}).")
    lines.append(f"- 그러나 \"외국어 영상은 짧게 머문다\"는 부분은 **캐나다에서만** 성립한다. "
                 f"CA: 1일 영상의 외국어 비중 {pct(n['ca_short'])} vs 5일 이상 {pct(n['ca_long'])}. "
                 f"US: 1일 {pct(n['us_short'])} vs 5일 이상 {pct(n['us_long'])} "
                 "— 미국에 오르는 외국어 영상(주로 K-pop)은 오히려 오래 머문다.\n")
    return lines


def section_hypothesis2(res):
    by_bin = res["hyp"]["by_bin"]
    std = res["hyp"]["standardized"].set_index(["behavior", "structure"])["foreign_share"]
    period = res["hyp"]["period"]

    lines = []
    lines.append("## 가설 2: 신규 자리 수를 통제한 비교 (트렌딩 일수 구간별 외국어 비중)\n")
    lines.append("| 트렌딩 일수 | 미국 (외국어/전체) | 캐나다 (외국어/전체) | CA ÷ US |")
    lines.append("|---|---:|---:|---:|")
    for b in by_bin["days_bin"].unique():
        us_row = bin_row(by_bin, "US", b)
        ca_row = bin_row(by_bin, "CA", b)
        us_text = f"{pct(us_row['foreign_share'])} ({int(us_row['n_foreign'])}/{int(us_row['n_videos'])})"
        if ca_row["n_videos"] == 0:
            ca_text = "영상 없음"
        else:
            ca_text = f"{pct(ca_row['foreign_share'])} ({int(ca_row['n_foreign'])}/{int(ca_row['n_videos'])})"
        if pd.notna(ca_row["foreign_share"]) and us_row["foreign_share"] > 0:
            ratio_text = f"{ca_row['foreign_share'] / us_row['foreign_share']:.1f}배"
        else:
            ratio_text = ""
        lines.append(f"| {b} | {us_text} | {ca_text} | {ratio_text} |")

    lines.append(f"\n- 직접표준화: 미국의 구간별 비율에 캐나다의 트렌딩 일수 분포를 적용하면 {pct(std[('US', 'CA')])} "
                 f"(실제 미국 {pct(std[('US', 'US')])}), 캐나다 비율에 미국 분포를 적용하면 {pct(std[('CA', 'US')])} "
                 f"(실제 캐나다 {pct(std[('CA', 'CA')])}).")
    lines.append("- 캐나다에는 10일 이상 머문 영상이 하나도 없다(최대 트렌딩 일수가 미국보다 훨씬 짧음).")

    # 기간 안정성 (2018-06은 기간 끝에서 잘린 달이라 제외)
    us_month = period[(period["country"] == "US") & (period["first_month"] < "2018-06")]
    ca_month = period[period["country"] == "CA"]
    first_days = us_month["mean_trending_days"].iloc[0]
    last_days = us_month["mean_trending_days"].iloc[-1]
    first_month = us_month["first_month"].iloc[0]
    last_month = us_month["first_month"].iloc[-1]
    lines.append(f"- 기간 안정성: 미국의 첫 진입 월별 평균 트렌딩 일수는 {first_days:.1f}일({first_month}) → "
                 f"{last_days:.1f}일({last_month})로 늘었지만, 월별 외국어 비중은 "
                 f"{pct(us_month['foreign_share'].min())}~{pct(us_month['foreign_share'].max())} 범위에서 뚜렷한 추세가 없다. "
                 f"캐나다는 매달 {pct(ca_month['foreign_share'].min())}~{pct(ca_month['foreign_share'].max())}로 안정적. "
                 "→ 미국 목록이 점점 '고여' 가는 동안에도 외국어 비중이 따라 움직이지 않았다 (`results/period.csv`, 그림 6).\n")
    return lines


def section_hypothesis3(res, n):
    comp = res["hyp"]["ca_composition"]
    lines = []
    lines.append("## 가설 3: 캐나다 외국어 영상의 언어 구성\n")
    lines.append("| 언어 | 영상 수 | 외국어 영상 중 비중 | 평균 트렌딩 일수 |")
    lines.append("|---|---:|---:|---:|")
    for _, r in comp.head(10).iterrows():
        lines.append(f"| {r['language_ko']} | {r['n_videos']:,} | {pct(r['share_of_foreign'])} | {r['mean_trending_days']:.2f} |")

    # 불어를 뺀 상위 5개 언어
    top_immigrant = comp[comp["title_lang"] != "fr"].head(5)
    top_texts = []
    for _, r in top_immigrant.iterrows():
        top_texts.append(f"{r['language_ko']} {pct(r['share_of_foreign'])}")
    lines.append(f"\n- 공용어 불어는 {pct(n['fr_share'])}에 그치고, 이민자 공동체 언어가 {pct(1 - n['fr_share'])}를 차지한다. "
                 f"상위: {', '.join(top_texts)}.")

    n_punjabi = comp.loc[comp["title_lang"] == "pa", "n_videos"].sum()
    lines.append(f"- 펀자브어는 구르무키 문자로 쓴 제목만 잡혀 {n_punjabi}개에 그친다. 로마자로 쓴 펀자브어·힌디어·우르두어·타밀어 제목"
                 "(예: 'Latest Punjabi Song 2018', 'ARY Digital Drama')은 제목만으로 판별할 수 없어 영어로 분류되었으므로, "
                 "이민자 언어 비중은 **과소 추정**이다.\n")
    return lines


def section_simulator(res, n):
    lines = []
    lines.append("## 목록 구조 시뮬레이터\n")
    lines.append(f"> {DISCLAIMER}\n")
    lines.append("- 트렌딩 일수 분포: 기하분포·이동 음이항분포·실제 분포 보간을 비교 (`results/sim_distribution_fit.csv`). "
                 f"US·CA 실제 분포와의 총변동거리 평균이 가장 작은 **{res['sim_method']}** 분포를 사용했다. "
                 "(기하분포는 CA에는 잘 맞지만 US의 '며칠 머무는 것이 보통'인 모양을 못 그려냄. "
                 "보간은 두 나라 사이의 N에서만 정의되어 슬라이더 범위 20~150을 덮지 못함)")
    lines.append("- 사용한 구간별 외국어 비율 r(b)와 표본 수 (영상 100개 미만 구간은 합침):\n")
    lines.append("| 나라 | 구간 | 영상 수 | 외국어 수 | r(b) |")
    lines.append("|---|---|---:|---:|---:|")
    for _, r in res["sim_rates"].iterrows():
        lines.append(f"| {r['country']} | {r['bin']} | {r['n_videos']:,} | {r['n_foreign']} | {pct(r['r'], 2)} |")

    lines.append("\n분해표 (`results/sim_decomposition.csv`):\n")
    lines.append("| 항목 | 고유 영상 기준 | 하루 목록 기준 |")
    lines.append("|---|---:|---:|")
    for _, r in res["sim_decomposition"].iterrows():
        name = r["항목"]
        if "비율" in name:
            digits = 0       # '구조로 설명되는 비율'은 정수 퍼센트로
        else:
            digits = 2
        lines.append(f"| {name} | {pct(r[COL_VIDEOS], digits)} | {pct(r[COL_ROWS], digits)} |")

    lines.append(f"\n- 시나리오 A(미국 행태 유지): 신규 자리를 캐나다만큼 늘려도 {pct(n['a_us'], 2)} → {pct(n['a_ca'], 2)}. "
                 "미국에서는 외국어 영상이 짧은 구간에 몰려 있지 않아 구조를 바꿔도 비중이 오르지 않는다.")
    lines.append(f"- 시나리오 B(캐나다 행태): 같은 행태라면 구조 차이만으로 {pct(n['b_us'], 2)} → {pct(n['b_ca'], 2)}로 커진다. "
                 "즉 구조는 '외국어 영상이 짧게 많이 오르는 시청 행태'가 있을 때에만 증폭기 역할을 한다.")
    lines.append(f"- 두 순서의 평균(샤플리 분해)으로 보면 두 나라 차이의 약 {pct(n['expl'], 0)}가 구조, "
                 f"나머지 {pct(1 - n['expl'], 0)}가 구조로 설명되지 않는 시청 행태 차이다.\n")
    return lines


def index_cell(rep, group, country, col):
    """대표성 지수 표의 칸 하나.  값이 없으면 '–', 전체 기준이면 괄호 안에 영상 수."""
    row = rep[(rep["country"] == country) & (rep["language_group"] == group)]
    if len(row) == 0 or pd.isna(row[col].iloc[0]):
        return "–"
    text = f"{row[col].iloc[0]:.2f}"
    if col == "index_all":
        text = text + f" ({int(row['n_videos'].iloc[0])})"
    return text


def section_representation(res):
    rep = res["rep"]
    has_ca = "CA" in set(rep["country"])
    lines = []
    lines.append("## 대표성 지수\n")
    lines.append("대표성 지수 = (목록 내 해당 언어 그룹 영상 비중) ÷ (인구 내 해당 언어 사용자 비중). 1이면 인구 비중만큼 오름.\n")
    lines.append("- US 인구: ACS 2017 1년 추정 C16001 (5세 이상, 가정 내 사용 언어)")
    if has_ca:
        lines.append("- CA 인구: Statistics Canada **2021** Census 98-10-0193-01 (가정에서 가장 자주 쓰는 언어, 단일 응답), "
                     "'Canada' 전체 행만 추출해 `data/raw/statcan_2021_98100193_canada.csv`로 저장. "
                     "전체 연령 − 0~4세 = 5세 이상. 복수 응답(약 4%)은 분자에서 제외. "
                     "영어가 서툰 인구 기준은 '첫 공용어: 영어·불어 모두 아님' 인구를 사용.")
    else:
        lines.append("- CA 인구 자료를 받지 못해 CA 대표성 지수는 생략했다.")

    lines.append("\n| 언어 그룹 | US 지수(전체) | US 지수(영어 서툰 인구) | CA 지수(전체) | CA 지수(공용어 서툰 인구) |")
    lines.append("|---|---:|---:|---:|---:|")
    for g in rep["language_group"].unique():
        name = GROUP_NAMES_KO.get(g, g)
        lines.append(f"| {name} | {index_cell(rep, g, 'US', 'index_all')} | {index_cell(rep, g, 'US', 'index_lep')} "
                     f"| {index_cell(rep, g, 'CA', 'index_all')} | {index_cell(rep, g, 'CA', 'index_lep')} |")
    lines.append("\n(괄호는 영상 수. 영상이 몇 개뿐인 그룹의 지수는 매우 불안정하므로 해석에 주의.)")

    us_rep = rep_table(rep, "US")
    lines.append(f"- 미국 최대 언어 소수집단인 스페인어 사용자(5세 이상의 {pct(us_rep.loc[SPANISH, 'share'])})는 목록에서 거의 보이지 않는다 "
                 f"(지수 {us_rep.loc[SPANISH, 'index_all']:.3f}, 영상 {int(us_rep.loc[SPANISH, 'n_videos'])}개). "
                 f"반면 한국어는 인구 비중 {pct(us_rep.loc[KOREAN, 'share'], 2)}에 비해 "
                 f"영상 비중이 {pct(us_rep.loc[KOREAN, 'video_share'], 2)}로 과대 대표된다 "
                 "— 공동체 수요보다 K-pop이라는 세계적 콘텐츠의 효과로 보인다.\n")
    return lines


def section_prelim(res, n):
    s = res["hyp"]["structure"].set_index("country")
    us_rep = rep_table(res["rep"], "US")
    lines = []
    lines.append("## 예비 분석과 달라진 점 (보고서 '예상과 다른 결과'용)\n")
    lines.append("| 지표 | 예비 분석 | 본 분석 |")
    lines.append("|---|---:|---:|")
    lines.append(f"| 비라틴 문자 제목 비중 CA / US | {pct(PRELIM['nonlatin_CA'])} / {pct(PRELIM['nonlatin_US'])} "
                 f"| {pct(s.loc['CA', 'nonlatin_share_videos'])} / {pct(s.loc['US', 'nonlatin_share_videos'])} |")
    lines.append(f"| 외국어(불어 등 라틴 문자 외국어 포함) 비중 CA / US | – "
                 f"| {pct(s.loc['CA', 'foreign_share_videos'])} / {pct(s.loc['US', 'foreign_share_videos'])} |")
    lines.append(f"| 하루 신규 진입 CA / US | {PRELIM['new_CA']} / {PRELIM['new_US']} "
                 f"| {s.loc['CA', 'mean_new_entries']:.1f} / {s.loc['US', 'mean_new_entries']:.1f} |")
    lines.append(f"| 전날 목록과 겹치는 비율 CA / US | {PRELIM['overlap_CA']} / {PRELIM['overlap_US']} "
                 f"| {s.loc['CA', 'mean_overlap_prev']:.2f} / {s.loc['US', 'mean_overlap_prev']:.2f} |")
    lines.append(f"| 1일 영상 중 외국어 비중 CA / US | {pct(PRELIM['oneday_foreign_CA'])} / {pct(PRELIM['oneday_foreign_US'])} "
                 f"| {pct(s.loc['CA', 'foreign_share_one_day'])} / {pct(s.loc['US', 'foreign_share_one_day'])} |")
    lines.append("")
    lines.append("1. 목록 구조 수치(신규 진입, 겹침 비율, 비라틴 문자 비중)는 예비 분석과 거의 같다 — 결측일 처리와 중복 제거 후에도 결론이 유지된다.")
    lines.append(f"2. CA 1일 영상의 외국어 비중이 {pct(PRELIM['oneday_foreign_CA'])} → {pct(s.loc['CA', 'foreign_share_one_day'])}로 커졌다. "
                 "문자 체계만 보던 예비 분석과 달리 불어·타갈로그어·베트남어 등 라틴 문자 외국어가 포함되었기 때문이다.")
    lines.append("3. **예상과 가장 다른 점**: 가설 1의 메커니즘(외국어 영상이 짧게 머물러서 미국에서는 진입이 어렵다)은 미국 데이터에서 확인되지 않았다. "
                 f"미국의 외국어 비중은 1일 구간 {pct(n['us_short'])}, 5일 이상 {pct(n['us_long'])}로 오히려 오래 머문 영상에서 더 높고, "
                 f"시뮬레이터에서도 미국 행태를 유지한 채 신규 자리를 늘리면 외국어 비중이 {pct(n['a_us'], 2)} → {pct(n['a_ca'], 2)}로 변하지 않는다(약간 감소).")
    lines.append(f"4. 미국의 스페인어 영상은 인구 비중(13%)에 비해 거의 없다(지수 {us_rep.loc[SPANISH, 'index_all']:.3f}). "
                 "제목 기반 판별이 스페인어 음악 제목(예: 'El Anillo')을 일부 놓친 점을 고려해도 차이가 매우 크다.\n")
    return lines


def example_rows(videos, langs, k=1):
    """언어마다 가장 먼저 트렌딩에 오른 영상 k개를 표의 줄로 만든다."""
    lines = []
    for lang in langs:
        sub = videos[videos["title_lang"] == lang].sort_values("first_date").head(k)
        for _, r in sub.iterrows():
            lines.append(f"| {lang_display_name(lang)} | {r['title']} | {r['channel_title']} | {int(r['trending_days'])}일 |")
    return lines


def section_samples(res):
    lines = []
    lines.append("## 데이터 샘플 (실제 영상 제목)\n")
    lines.append("| 언어 | 제목 | 채널 | 트렌딩 일수 |")
    lines.append("|---|---|---|---:|")
    lines.append("| **캐나다** | | | |")
    lines += example_rows(res["videos"]["CA"], ["zh", "fr", "ar", "ko", "ta", "pa"])
    lines.append("| **미국** | | | |")
    lines += example_rows(res["videos"]["US"], ["ko", "es", "ja", "ru"])
    lines.append("")
    return lines


def section_accuracy(res):
    lines = []
    lines.append("## 언어 판별 정확도\n")
    acc = res.get("acc")
    if acc is not None and len(acc) > 0:
        for _, r in acc.iterrows():
            line = (f"- {r['country']}: 라벨 {int(r['n_labeled'])}개, 언어 일치율 {pct(r['lang_accuracy'])}, "
                    f"외국어 여부 일치율 {pct(r['foreign_accuracy'])}, ")
            # 표본에 외국어 영상이 없으면 정밀도·재현율을 계산할 수 없음 (값이 NaN)
            if pd.isna(r["foreign_precision"]) and pd.isna(r["foreign_recall"]):
                line += "외국어 정밀도·재현율은 표본에 외국어 영상이 없어 계산 불가"
            else:
                line += f"외국어 정밀도 {pct(r['foreign_precision'])}, 재현율 {pct(r['foreign_recall'])}"
            lines.append(line)
    else:
        lines.append("- 아직 수동 라벨이 없다. `results/lang_sample_US.csv`, `results/lang_sample_CA.csv`의 manual_label 칸에 "
                     "언어 코드(en, fr, ko, zh, ar, unknown …)를 채운 뒤 `python run_all.py`를 다시 실행하면 여기에 정확도가 표시된다.")
    lines.append("")
    return lines


def section_limits(res):
    n_us_foreign = int(res["videos"]["US"]["is_foreign"].sum())
    lines = []
    lines.append("## 한계\n")
    lines.append("1. **제목 기반 언어 판별**: 로마자로 쓴 힌디어·펀자브어·우르두어·타밀어·타갈로그어 제목은 영어로 분류되어 "
                 "CA의 외국어(특히 남아시아 언어) 비중이 과소 추정된다. "
                 "K-pop처럼 영어 제목에 한글이 섞인 영상은 한국어로 분류했다. 짧은 라틴 문자 스페인어 제목도 일부 영어로 분류된다.")
    lines.append("2. **트렌딩 일수의 절단**: 수집 기간 시작·끝 무렵 영상과 결측 8일 전후 영상은 실제보다 트렌딩 일수가 짧게 잡힌다.")
    lines.append("3. **시뮬레이터는 가정 시나리오**: 트렌딩 일수별 외국어 비율 r(b)가 구조가 바뀌어도 그대로라고 가정한다. "
                 "실제로는 자리가 늘면 다른 종류의 영상이 들어올 수 있다. "
                 f"미국의 외국어 영상은 {n_us_foreign}개뿐이라 구간별 비율의 신뢰구간이 넓다.")
    lines.append("4. **인구 자료의 시점·정의 차이**: US는 ACS 2017(가정 내 사용 언어), CA는 2021 Census(가정에서 가장 자주 쓰는 언어)로 "
                 "시점과 질문이 다르다. "
                 "또 유튜브 시청자는 인구 전체가 아니며, 해외 시청자의 영향도 구분할 수 없다.")
    lines.append("5. **인과 해석 불가**: 트렌딩 선정 알고리즘은 공개되지 않아 '왜'에 대한 답은 관측 자료에 기반한 설명일 뿐이다.")
    return lines


# ======================================================================
# 전체 작성
# ======================================================================
def write_summary(res, path):
    """summary.md 파일을 만든다. res: run_all.run_pipeline()의 결과"""
    n = key_numbers(res)
    lines = []
    lines += section_header(res)
    lines += section_overview(res, n)
    lines += section_hypothesis1(res, n)
    lines += section_hypothesis2(res)
    lines += section_hypothesis3(res, n)
    lines += section_simulator(res, n)
    lines += section_representation(res)
    lines += section_prelim(res, n)
    lines += section_samples(res)
    lines += section_accuracy(res)
    lines += section_limits(res)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[요약] {path.relative_to(path.parent.parent)} 작성")
