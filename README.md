# 같은 영어권, 다른 인기 급상승: 미국과 캐나다 유튜브 트렌딩의 외국어 영상

> **연구 질문** 같은 영어권인데, 왜 미국 유튜브 인기 급상승에는 캐나다와 달리 외국어 영상이 거의 오르지 않는가?

| 가설 | 내용 |
|---|---|
| 가설 1 (목록 구조) | 미국 목록은 전날 영상이 대부분 유지되어 하루 신규 진입 자리가 캐나다의 약 1/4이다. 외국어 영상은 짧게 머무는 경우가 많아 미국에서는 진입이 어렵다. |
| 가설 2 (구조 외 요인) | 신규 자리 수를 통제해도(같은 트렌딩 일수끼리 비교) 미국의 외국어 비중은 캐나다보다 크게 낮다. |
| 가설 3 (언어 구성) | 캐나다에서 오르는 외국어 영상은 공용어인 불어보다 이민자 공동체 언어가 중심이다. |
| 추가 | 언어별 대표성 지수 = 목록 내 해당 언어 영상 비중 ÷ 인구 내 해당 언어 사용자 비중 |

결과 요약은 [results/summary.md](results/summary.md)에 있다.

## 폴더 구조

```
youtube-trending-language/
├── data/raw/              # 원본 CSV
│   ├── USvideos.csv, CAvideos.csv            # Kaggle "Trending YouTube Video Statistics"
│   ├── ACS_2017_C16001.csv                   # 미국 ACS 2017 1년 추정, 가정 내 사용 언어(5세 이상)
│   └── statcan_2021_98100193_canada.csv      # 캐나다 2021 인구조사 98-10-0193-01 중 'Canada' 행만 추출
├── data/processed/        # 정제·생성된 CSV 
├── src/
│   ├── preprocess.py      # 전처리 (중복 제거, 날짜 변환, 카테고리 이름, 결측일 표시, ACS 계층 분리)
│   ├── language.py        # 제목 언어 판별, ACS 그룹 매핑, 정확도 검증 표본
│   ├── structure.py       # 목록 구조 지표, 가설 1·2·3
│   ├── representation.py  # 대표성 지수 (+ StatCan 원본에서 Canada 행 추출)
│   ├── simulate.py        # 목록 구조 시뮬레이터 계산
│   ├── figures.py         # 보고서용 그래프
│   └── report.py          # results/summary.md 작성
├── run_all.py             # 전체 분석을 한 번에 실행
├── app.py                 # Streamlit 데모
├── results/               # 결과 표(CSV), summary.md, 언어 판별 검증 표본
├── figures/               # 보고서용 그래프(png)
├── requirements.txt
└── README.md
```

## 환경 설정

- **Python 3.10 ~ 3.13** (3.13.5에서 확인). Python 3.14는 고정한 pandas 버전의 설치 파일이 없어 권장하지 않습니다.
- 그래프의 한글은 운영체제의 한글 폰트를 사용합니다 (Windows: 맑은 고딕, macOS: AppleGothic, Linux: `sudo apt install fonts-nanum`).

```bash
git clone https://github.com/423min/youtube-trending-language.git
cd youtube-trending-language

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

## 실행 방법

```bash
python run_all.py          # 전처리 → 언어 판별 → 가설 검증 → 대표성 지수 → 시뮬레이터 → 그래프 → summary.md
streamlit run app.py       # 데모 (브라우저에서 http://localhost:8501)
```

- `run_all.py`는 저장소에 포함된 언어 판별 캐시(`data/processed/title_lang_cache.csv`)를 쓰면 약 20초 걸립니다.
- 언어 판별까지 처음부터 다시 하려면 `python run_all.py --no-cache` (약 5분). `DetectorFactory.seed = 0`으로 고정했으므로 같은 결과가 나옵니다.
- `app.py`는 `data/processed/`의 결과를 읽습니다. 결과 파일이 없으면 분석을 먼저 자동 실행합니다.

### 결과 재현

| 산출물 | 만드는 함수 |
|---|---|
| `data/processed/{US,CA}_clean.csv` | `src/preprocess.py` `preprocess_videos()` |
| `data/processed/{US,CA}_videos.csv`, `_daily.csv` | `src/structure.py` `video_table()`, `daily_table()` |
| `results/structure_summary.csv` (가설 1) | `structure_summary()` |
| `results/by_bin.csv` (가설 2), `by_bin_nonofficial.csv` (불어 제외) | `foreign_by_bin()` |
| `results/period.csv` (기간 안정성) | `period_stability()` |
| `results/ca_composition.csv` (가설 3) | `ca_language_composition()` |
| `results/representation_index.csv` | `src/representation.py` `representation_index()` |
| `results/sim_*.csv` | `src/simulate.py` `make_simulator()`, `compare_distributions()` |
| `figures/*.png` | `src/figures.py` |
| `results/summary.md` | `src/report.py` `write_summary()` |

### 캐나다 인구 자료 (선택)

`data/raw/statcan_2021_98100193_canada.csv`는 Statistics Canada 표 [98-10-0193-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=9810019301)
(약 8GB)에서 'Canada' 전체·성별 전체·(전체 연령, 0~4세) 행만 뽑은 것입니다. 원본을 받아 직접 다시 추출하려면:

```bash
python -m src.representation --extract-statcan <경로>/98100193.csv <경로>/98100193_MetaData.csv
```

## 데이터 처리 요약

- 원본은 `encoding_errors="replace"`로 읽습니다. 완전 중복 행 제거(US 48행), 같은 영상이 같은 날 두 번 기록된 경우 조회수가 큰 행만 남김(US 2건).
- `trending_date`("yy.dd.mm") → 날짜, `publish_time`(UTC) → 현지 시각(America/New_York, America/Toronto).
- 카테고리 이름은 JSON 대신 `src/preprocess.py`의 `CATEGORY_NAMES` 딕셔너리로 매핑.
- 두 나라 공통 결측 8일(2018-01-10~11, 2018-04-08~13). 전날 목록이 없는 날(첫날, 결측 직후 날)은 `after_gap=True`로 표시하고 '전날 대비 신규 진입' 계산에서 뺍니다.
- 영상의 대표 제목은 처음 트렌딩에 오른 날의 제목입니다.

## 언어 판별 규칙 (`src/language.py`)

1. **문자 체계**: 한글·가나·한자·아랍·키릴·데바나가리·구르무키·타밀 등 비라틴 문자가 **3자 이상**이면 가장 많은 문자 체계로 언어를 정합니다.
   - 가나가 있으면 일본어, 한자만 있으면 중국어.
   - 아랍 문자(아랍어/페르시아어/우르두어), 키릴 문자(러시아어/우크라이나어/불가리아어/마케도니아어), 데바나가리(힌디어/마라티어/네팔어)는 그 문자 부분만 langdetect로 세부 언어를 고릅니다.
   - 영어 제목에 한글 이름이 섞인 K-pop 제목(예: `BTS (방탄소년단) 'FAKE LOVE' Official MV`)은 한국어로 분류됩니다.
2. **라틴 문자 제목**: URL·숫자·이모지·문장부호를 지우고 **소문자로 바꾼 뒤**(전부 대문자인 제목의 오판 방지) langdetect(`DetectorFactory.seed = 0`)로 판별하고, 아래 보정을 적용합니다.
   - ① 글자 10자 미만 또는 단어 2개 미만이면 `unknown` (외국어로 세지 않음)
   - ② langdetect 후보를 확률 순으로 보며 영어가 먼저 나오면 영어
   - ③ 외국어 후보는 **그 언어의 기능어 근거**가 있을 때만 인정: 영어와 겹치지 않는 기능어(le, les, et, el, los, que, ang, mga …)가 서로 다른 2개 이상이거나, 1개(2글자 이상) + 악센트 문자(é, ñ …) 또는 langdetect 확률 0.9 이상이면서 영어 기능어가 없을 때.
     기능어 목록이 없는 언어(et, so, cy, af, no, sv 등)는 고유명사가 많은 영어 제목의 오판이 대부분이라 인정하지 않습니다 (예: "Polar bear cub audio" → ro, "Nintendo Labo" → es 로 오판되던 것을 바로잡음).
   - ④ 영어 기능어가 외국어 기능어보다 많으면 영어
   - ⑤ 인정되는 후보가 없으면 영어
3. **한계**: 로마자로 쓴 힌디어·펀자브어·우르두어·타밀어 제목(예: `Khaani - Episode 25 | HAR PAL GEO`)은 제목만으로 판별할 수 없어 영어로 분류됩니다.

### ACS 언어 그룹 매핑

| ACS 그룹 | 판별 언어 코드 |
|---|---|
| Spanish | es |
| French, Haitian, or Cajun | fr, ht |
| German or other West Germanic | de, nl, af, yi |
| Russian, Polish, or other Slavic | ru, uk, bg, mk, pl, cs, sk, hr, sl, sr |
| Other Indo-European | it, pt, ro, ca, el, sq, lt, lv, cy, ga, sv, da, no, hy, hi, mr, ne, pa, gu, bn, or, si, ur, fa |
| Korean / Chinese / Vietnamese / Tagalog / Arabic | ko / zh, zh-cn, zh-tw / vi / tl / ar |
| Other Asian and Pacific Island | **ja(일본어)**, th, id, lo, km, my, ta, te, kn, ml |
| Other and unspecified | he, tr, hu, fi, et, sw, so, am, ka 및 목록에 없는 언어 |

ACS에는 일본어 그룹이 따로 없으므로 ACS 분류와 같이 일본어·태국어·드라비다어(타밀어 등)는 'Other Asian and Pacific Island'로, 북게르만어(스웨덴어 등)는 'Other Indo-European'으로 넣었습니다.
캐나다 인구조사 언어도 같은 12개 그룹으로 재분류했습니다 (`src/representation.py`의 `STATCAN_TO_ACS`).

### 정확도 검증

`results/lang_sample_US.csv`, `results/lang_sample_CA.csv`에 나라별 무작위 100개(seed 2024) 판별 결과가 있습니다.
`manual_label` 칸에 직접 확인한 언어 코드(en, fr, ko, zh, ar, ta, unknown …)를 채우고 `python run_all.py`를 다시 실행하면
`results/lang_accuracy.csv`와 summary.md에 정확도가 표시됩니다. (라벨이 채워진 파일은 다시 실행해도 덮어쓰지 않습니다.)

## 목록 구조 시뮬레이터의 가정 (`src/simulate.py`)

> **이 시뮬레이터는 유튜브 알고리즘을 재현한 것이 아닙니다.** 실제 데이터의 '트렌딩 일수별 외국어 비율'을 바탕으로 목록 구조만 바꿔 본 가정 시나리오입니다.

1. 나라별 트렌딩 일수 구간 b(1, 2, 3, 4, 5~9, 10일+)의 외국어 비율 r(b)를 실제 데이터에서 계산합니다. 영상이 100개 미만인 긴 구간은 앞 구간과 합칩니다 (캐나다는 10일+ 영상이 없어 '5일+'로 합쳐짐).
2. 목록 크기 L=200이 고정일 때 하루 신규 자리가 N이면 평균 트렌딩 일수는 L/N입니다. 이 평균을 갖는 분포 p_N(d)로 **이동 음이항분포**(1 + 음이항)를 씁니다.
   - 기하분포·이동 음이항분포·실제 두 분포 보간을 비교했습니다 (`results/sim_distribution_fit.csv`). 기하분포는 캐나다에는 잘 맞지만 미국의 '며칠 머무는 것이 보통'인 모양을 못 그립니다. 보간은 두 나라 사이의 N에서만 정의됩니다.
   - 음이항의 형태모수 k는 두 나라 실제값을 적률법으로 추정하고, log(평균 일수)에 대해 선형 보간합니다(범위 밖은 끝값 고정).
3. 기대 외국어 비중: 고유 영상 기준 Σ p_N(d)·r(d), 하루 목록 기준 Σ p_N(d)·d·r(d) / Σ p_N(d)·d.
4. 시나리오 A = 미국 r(b) + N 변경 (구조만 변경), 시나리오 B = 캐나다 r(b) + N 변경 (구조 + 시청 행태 변경).
5. 분해: 구조 효과를 두 순서(미국 행태 고정 / 캐나다 행태 고정)로 계산해 평균(샤플리 분해)하고, 나머지를 '구조로 설명되지 않는 차이'로 봅니다.
6. 핵심 가정: r(b)는 구조가 바뀌어도 변하지 않습니다. 미국의 외국어 영상은 60개뿐이라 구간별 r(b)의 불확실성이 큽니다.

## 데이터 출처

- Mitchell J, *Trending YouTube Video Statistics*, Kaggle (2017-11-14 ~ 2018-06-14)
- U.S. Census Bureau, American Community Survey 2017 1-Year Estimates, Table C16001
- Statistics Canada, 2021 Census of Population, Table 98-10-0193-01
