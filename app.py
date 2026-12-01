"""Streamlit 데모:  streamlit run app.py

탭 1 목록 구조 시뮬레이터 / 탭 2 대표성 지수 / 탭 3 제목 언어 판별기
계산은 모두 src/ 의 함수를 불러와서 한다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import language, simulate

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
COLOR = {"US": "#2a78d6", "CA": "#eb6834"}
NAME = {"US": "미국", "CA": "캐나다"}

# 판정 근거 코드 → 화면에 보여 줄 설명
RULE_KO = {"script": "문자 체계(유니코드 범위)", "langdetect": "langdetect",
           "langdetect+stopwords": "langdetect + 해당 언어 기능어 확인",
           "fix_no_foreign_evidence": "보정: 외국어 근거가 없어 영어로 판정",
           "fix_more_english_words": "보정: 영어 기능어가 더 많아 영어로 판정",
           "too_short": "너무 짧아 판별 불가", "langdetect_error": "판별 불가"}

st.set_page_config(page_title="미국 vs 캐나다 유튜브 인기 급상승", layout="wide")
# 글자 크기를 키우는 CSS (발표 화면용)
st.markdown("""
<style>
html, body, [class*="css"] { font-size: 20px; }
h1 { font-size: 2.1rem !important; }
.stTabs [data-baseweb="tab"] p { font-size: 1.3rem; font-weight: 700; }
[data-testid="stMetricValue"] { font-size: 2.6rem; }
[data-testid="stMetricLabel"] p { font-size: 1.1rem; }
.big { font-size: 1.35rem; line-height: 1.7; }
</style>""", unsafe_allow_html=True)


# ======================================================================
# 데이터 불러오기
# @st.cache_data / @st.cache_resource: 한 번 계산한 결과를 기억해 두고 다시 계산하지 않게 하는 표시
# ======================================================================
@st.cache_data(show_spinner="분석 데이터를 불러오는 중…")
def load_videos():
    """run_all.py가 만든 영상 단위 표를 읽는다. 없으면 분석을 먼저 실행한다."""
    import run_all
    us_file = PROCESSED / "US_videos.csv"
    ca_file = PROCESSED / "CA_videos.csv"
    if not us_file.exists() or not ca_file.exists():
        run_all.run_pipeline(make_outputs=False)
    return run_all.load_video_tables()


@st.cache_resource(show_spinner="시뮬레이터 준비 중…")
def get_simulator(exclude_french):
    """시뮬레이터를 만든다. exclude_french=True면 캐나다 공용어인 불어를 외국어에서 뺀다."""
    videos = load_videos()
    if exclude_french:
        new_videos = {}
        for cc in videos:
            v = videos[cc].copy()
            v["is_foreign"] = v["is_foreign"] & ~v["is_french"]
            new_videos[cc] = v
        videos = new_videos

    # run_all.py가 고른 분포를 그대로 사용 (파일이 없으면 음이항분포)
    method = "negbin"
    fit_path = RESULTS / "sim_distribution_fit.csv"
    if fit_path.exists():
        method, scores = simulate.choose_method(pd.read_csv(fit_path))
    return simulate.make_simulator(videos, method)


@st.cache_data
def get_curve(exclude_french):
    return simulate.curve(get_simulator(exclude_french), np.arange(20, 151))


@st.cache_data
def load_representation():
    return pd.read_csv(RESULTS / "representation_index.csv", encoding="utf-8-sig")


st.title("같은 영어권, 다른 인기 급상승 — 미국 vs 캐나다의 외국어 영상")
tab1, tab2, tab3 = st.tabs(["① 목록 구조 시뮬레이터", "② 대표성 지수", "③ 제목 언어 판별기"])

# ======================================================================
# 탭 1: 목록 구조 시뮬레이터
# ======================================================================
with tab1:
    st.markdown('<p class="big">미국의 하루 신규 진입 자리 <b>N</b>이 캐나다만큼 많았다면, '
                '미국 목록의 외국어 비중은 얼마나 올라갔을까?</p>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1])
    with c1:
        n = st.slider("하루 신규 진입 자리 N (목록 크기 200 고정)", 20, 150, 30, step=1)
    with c2:
        basis = st.radio("기준", ["고유 영상", "하루 목록"], horizontal=True)
        excl = st.checkbox("불어 제외 (캐나다 공용어)", value=False)
    if basis == "고유 영상":
        b = "videos"
    else:
        b = "rows"

    sim = get_simulator(excl)
    curve = get_curve(excl)
    observed = sim["observed"]
    a_val = simulate.scenario(sim, n, "US")[b]                      # 시나리오 A
    b_val = simulate.scenario(sim, n, "CA")[b]                      # 시나리오 B
    a0 = simulate.scenario(sim, observed["US"]["N"], "US")[b]       # 실제 미국 N에서의 A

    m1, m2, m3 = st.columns(3)
    m1.metric("실제 미국", f"{observed['US'][b]:.1%}", help=f"N=약 {observed['US']['N']:.0f}")
    m2.metric("A: 구조만 변경 (미국 행태)", f"{a_val:.1%}", f"{(a_val - a0) * 100:+.1f}%p")
    m3.metric("B: 구조 + 시청 행태 (캐나다 행태)", f"{b_val:.1%}", f"{(b_val - a0) * 100:+.1f}%p")

    # 곡선 그래프
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["N"], y=curve[f"A_{b}"], name="A: 구조만 변경",
                             line=dict(color=COLOR["US"], width=4),
                             hovertemplate="N=%{x}<br>A=%{y:.2%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=curve["N"], y=curve[f"B_{b}"], name="B: 구조 + 시청 행태 변경",
                             line=dict(color=COLOR["CA"], width=4),
                             hovertemplate="N=%{x}<br>B=%{y:.2%}<extra></extra>"))
    # 실제 두 나라 위치
    for cc in ["US", "CA"]:
        obs = observed[cc]
        fig.add_trace(go.Scatter(x=[obs["N"]], y=[obs[b]], mode="markers+text", name=f"실제 {NAME[cc]}",
                                 marker=dict(size=18, color=COLOR[cc], line=dict(color="white", width=3)),
                                 text=[f"실제 {NAME[cc]} {obs[b]:.1%}"], textposition="top center",
                                 textfont=dict(size=18),
                                 hovertemplate=f"실제 {NAME[cc]}: N=%{{x:.0f}}, %{{y:.2%}}<extra></extra>"))
    for ref in [30, 119]:                       # 미국·캐나다 실제 N 근처의 점선
        fig.add_vline(x=ref, line=dict(color="#c3c2b7", width=1, dash="dot"))
    fig.add_vline(x=n, line=dict(color="#52514e", width=2))     # 슬라이더로 고른 N
    fig.add_trace(go.Scatter(x=[n, n], y=[a_val, b_val], mode="markers", showlegend=False,
                             marker=dict(size=14, color=[COLOR["US"], COLOR["CA"]]), hoverinfo="skip"))
    fig.update_layout(height=470, font=dict(size=18), margin=dict(l=10, r=10, t=30, b=10),
                      yaxis=dict(tickformat=".0%", title="기대 외국어 비중", rangemode="tozero"),
                      xaxis=dict(title="하루 신규 진입 자리 N"), legend=dict(orientation="h", y=1.12),
                      plot_bgcolor="white", hovermode="closest")
    fig.update_xaxes(gridcolor="#e4e3df")
    fig.update_yaxes(gridcolor="#e4e3df")
    st.plotly_chart(fig, use_container_width=True)

    explained = (a_val - a0) * 100
    unexplained = (b_val - a_val) * 100
    st.markdown(f'<p class="big">📌 <b>구조로 설명되는 부분</b>: {explained:+.1f}%p &nbsp;/&nbsp; '
                f'<b>설명되지 않는 부분(시청 행태)</b>: {unexplained:+.1f}%p '
                f'(N={n}일 때)</p>', unsafe_allow_html=True)
    st.caption("※ " + simulate.DISCLAIMER)

    with st.expander("계산에 쓴 트렌딩 일수 구간별 외국어 비율 r(b)와 표본 수"):
        tables = []
        for cc in sim["rate_tables"]:
            t = sim["rate_tables"][cc].copy()
            t["나라"] = NAME[cc]
            tables.append(t)
        rate_view = pd.concat(tables)[["나라", "bin", "n_videos", "n_foreign", "r"]]
        rate_view = rate_view.rename(columns={"bin": "트렌딩 일수", "n_videos": "영상 수",
                                              "n_foreign": "외국어 영상 수", "r": "외국어 비율"})
        st.dataframe(rate_view, hide_index=True)

# ======================================================================
# 탭 2: 대표성 지수
# ======================================================================
with tab2:
    rep = load_representation()
    c1, c2 = st.columns(2)
    countries = []
    for cc in ["US", "CA"]:
        if cc in set(rep["country"]):
            countries.append(cc)
    cc = c1.radio("나라", countries, format_func=lambda x: NAME[x], horizontal=True)
    basis2 = c2.radio("인구 기준", ["전체 인구", "영어가 서툰 인구"], horizontal=True)
    if basis2 == "전체 인구":
        col = "index_all"
    else:
        col = "index_lep"

    d = rep[(rep["country"] == cc) & (rep["language_group"] != "English")].copy()
    d["이름"] = d["language_group"].map(language.GROUP_NAMES_KO)
    d = d.dropna(subset=[col]).sort_values(col)          # 값이 없는 그룹은 빼고 작은 순서로
    shown = d[col].clip(lower=0.003)                     # 로그 축에 0은 못 그리므로 아주 작은 값으로
    bar_texts = []
    for value, count in zip(d[col], d["n_videos"]):
        bar_texts.append(f"{value:.2f} ({count}개)")

    fig2 = go.Figure(go.Bar(
        x=shown, y=d["이름"], orientation="h", marker_color=COLOR[cc],
        text=bar_texts, textposition="outside",
        textfont=dict(size=17), hovertemplate="%{y}: %{text}<extra></extra>"))
    fig2.add_vline(x=1, line=dict(color="#0b0b0b", width=2, dash="dash"),
                   annotation_text="1 = 인구 비중만큼", annotation_font_size=16)
    fig2.update_layout(height=600, font=dict(size=17), margin=dict(l=10, r=40, t=30, b=10),
                       xaxis=dict(type="log", range=[np.log10(0.003), np.log10(80)], title="대표성 지수 (로그 축)",
                                  gridcolor="#e4e3df"),
                       plot_bgcolor="white")
    st.plotly_chart(fig2, use_container_width=True)

    # 그래프 아래 설명 문장
    caption = "대표성 지수 = 목록 내 해당 언어 영상 비중 ÷ 인구 내 해당 언어 사용자 비중. "
    if col == "index_lep":
        if cc == "US":
            caption += ("영어가 서툰 인구 기준: (그룹 영상 ÷ 비영어 영상) ÷ "
                        "(그룹의 영어 서툰 인구 ÷ 전체 영어 서툰 인구). ")
        else:
            caption += ("공용어가 서툰 인구 기준: (그룹 영상 ÷ 영어·불어 외 영상) ÷ "
                        "(그룹의 '영어·불어 모두 못함' 인구 비중). 불어는 해당 없음. ")
    if cc == "US":
        caption += "인구: ACS 2017 C16001"
    else:
        caption += "인구: Statistics Canada 2021 Census 98-10-0193-01"
    caption += " / 괄호는 영상 수 — 영상이 몇 개뿐인 그룹은 값이 불안정합니다."
    st.caption(caption)

# ======================================================================
# 탭 3: 제목 언어 판별기
# ======================================================================
with tab3:
    title = st.text_input("유튜브 영상 제목을 입력하세요", value="BTS (방탄소년단) 'FAKE LOVE' Official MV")
    if title.strip() != "":
        lang, rule = language.detect_title_language(title)
        group = language.lang_to_group(lang)
        c1, c2 = st.columns(2)
        c1.metric("판별된 언어", f"{language.lang_display_name(lang)} ({lang})")
        c2.metric("ACS 언어 그룹", language.GROUP_NAMES_KO.get(group, group))
        st.caption(f"판정 근거: {RULE_KO.get(rule, rule)}")

        # 같은 언어로 판별된 영상이 두 나라 목록에 얼마나 있었는지
        videos = load_videos()
        rows = []
        for cc in ["US", "CA"]:
            v = videos[cc]
            sub = v[v["title_lang"] == lang]
            if len(sub) > 0:
                mean_days = f"{sub['trending_days'].mean():.2f}일"
            else:
                mean_days = "–"
            rows.append({"나라": NAME[cc], "같은 언어 영상 수": len(sub),
                         "목록 내 비중": f"{len(sub) / len(v):.2%}",
                         "평균 트렌딩 일수": mean_days,
                         "전체 평균 트렌딩 일수": f"{v['trending_days'].mean():.2f}일"})
        st.markdown(f'<p class="big">"{language.lang_display_name(lang)}" 제목 영상이 인기 급상승에 오른 횟수</p>',
                    unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        # 실제 제목 예시: 캐나다에 그 언어 영상이 있으면 캐나다, 없으면 미국에서 5개
        ca_same = videos["CA"][videos["CA"]["title_lang"] == lang]
        us_same = videos["US"][videos["US"]["title_lang"] == lang]
        if len(ca_same) > 0:
            examples = ca_same.head(5)
        else:
            examples = us_same.head(5)
        if len(examples) > 0:
            with st.expander("같은 언어로 판별된 실제 제목 예시"):
                st.dataframe(examples[["title", "channel_title", "trending_days"]]
                             .rename(columns={"title": "제목", "channel_title": "채널", "trending_days": "트렌딩 일수"}),
                             hide_index=True, use_container_width=True)
