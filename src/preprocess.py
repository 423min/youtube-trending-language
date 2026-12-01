"""전처리: Kaggle "Trending YouTube Video Statistics"(US, CA)와 ACS 2017 C16001.

- 원본 파일(data/raw/)은 읽기만 하고 절대 수정하지 않는다.
- 결과는 data/processed/ 에 CSV로 저장한다.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent      # 프로젝트 폴더
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

COUNTRIES = ["US", "CA"]

# 나라별 현지 시간대 (publish_time은 UTC로 기록되어 있음)
LOCAL_TZ = {"US": "America/New_York", "CA": "America/Toronto"}

# 카테고리 번호 → 이름 (원래 JSON 파일에 있던 내용을 옮김. US와 CA는 29번만 다름)
CATEGORY_NAMES = {
    1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 15: "Pets & Animals",
    17: "Sports", 18: "Short Movies", 19: "Travel & Events", 20: "Gaming",
    21: "Videoblogging", 22: "People & Blogs", 23: "Comedy", 24: "Entertainment",
    25: "News & Politics", 26: "Howto & Style", 27: "Education",
    28: "Science & Technology", 29: "Nonprofits & Activism", 30: "Movies",
    31: "Anime/Animation", 32: "Action/Adventure", 33: "Classics", 34: "Comedy",
    35: "Documentary", 36: "Drama", 37: "Family", 38: "Foreign", 39: "Horror",
    40: "Sci-Fi/Fantasy", 41: "Thriller", 42: "Shorts", 43: "Shows", 44: "Trailers",
}

# 분석에 쓰지 않아 삭제하는 컬럼
DROP_COLS = ["thumbnail_link", "description", "tags", "comments_disabled",
             "ratings_disabled", "video_error_or_removed"]


def load_raw_videos(country):
    """원본 CSV를 읽는다. 깨진 글자는 대체 문자(�)로 바꿔서 읽는다."""
    path = RAW_DIR / f"{country}videos.csv"
    return pd.read_csv(path, encoding="utf-8", encoding_errors="replace",
                       dtype={"video_id": str})


def remove_duplicates(df):
    """① 완전히 같은 행 제거
    ② 같은 영상이 같은 날 두 번 기록되었으면 조회수가 큰 행만 남김"""
    n_before = len(df)
    df = df.drop_duplicates()
    print(f"  완전 중복 행 제거: {n_before - len(df):,}행")

    n_before = len(df)
    df = df.sort_values("views", ascending=False)                       # 조회수 큰 행이 위로
    df = df.drop_duplicates(["video_id", "trending_date"], keep="first")  # 위쪽(조회수 큰) 행만 남김
    print(f"  같은 날 중복 기록 제거(조회수 큰 행 유지): {n_before - len(df):,}건")
    return df.reset_index(drop=True)


def convert_dates(df, country):
    """trending_date("yy.dd.mm" 형식 글자)를 날짜로, publish_time(UTC)을 현지 시각으로 변환."""
    df["trending_date"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m")
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True)
    local = df["publish_time"].dt.tz_convert(LOCAL_TZ[country])
    # CSV 저장 시 시간대 표기가 섞이지 않도록, 현지 시각은 시간대 정보를 떼고 저장
    df["publish_time_local"] = local.dt.tz_localize(None)
    df["publish_date_local"] = df["publish_time_local"].dt.normalize()   # 시각을 떼고 날짜만
    return df


def add_category_names(df):
    """카테고리 번호를 이름으로 바꾼 category 컬럼 추가. 표에 없는 번호는 'Unknown'."""
    df["category"] = df["category_id"].map(CATEGORY_NAMES).fillna("Unknown")
    n_unknown = int((df["category"] == "Unknown").sum())
    if n_unknown > 0:
        print(f"  매핑되지 않은 카테고리: {n_unknown}행")
    return df


def find_missing_dates(dates):
    """수집 기간(첫날~마지막 날) 중 목록이 아예 없는 날짜를 찾는다."""
    all_days = pd.date_range(dates.min(), dates.max(), freq="D")   # 하루 간격의 모든 날짜
    return all_days.difference(pd.DatetimeIndex(dates.unique()))   # 그중 데이터에 없는 날짜


def mark_after_gap(df):
    """전날 목록이 없는 날(빠진 날 바로 다음 날, 첫날)을 after_gap=True로 표시.
    이런 날은 '전날 대비 신규 진입'을 계산할 수 없으므로 신규 진입 통계에서 제외한다."""
    dates = set(df["trending_date"].unique())
    after_gap = {}
    for d in dates:
        yesterday = d - pd.Timedelta(days=1)
        after_gap[d] = yesterday not in dates
    df["after_gap"] = df["trending_date"].map(after_gap)
    return df


def preprocess_videos(country):
    """한 나라의 영상 CSV 전처리 전체 과정."""
    print(f"[{country}] 원본 읽기")
    df = load_raw_videos(country)
    print(f"  원본: {len(df):,}행 × {df.shape[1]}열")
    n_bad = int(df["title"].astype(str).str.contains("�").sum())
    print(f"  제목에 깨진 문자(�)가 포함된 행: {n_bad:,}")

    df = remove_duplicates(df)
    df = convert_dates(df, country)
    df = add_category_names(df)
    df = df.drop(columns=DROP_COLS)
    df = mark_after_gap(df)
    df["country"] = country
    df = df.sort_values(["trending_date", "views"], ascending=[True, False]).reset_index(drop=True)

    missing = find_missing_dates(df["trending_date"])
    first_day = df["trending_date"].min().date()
    last_day = df["trending_date"].max().date()
    print(f"  정제 후: {len(df):,}행, 고유 영상 {df['video_id'].nunique():,}개, "
          f"수집일 {df['trending_date'].nunique()}일 ({first_day} ~ {last_day})")
    print(f"  빠진 날짜 {len(missing)}일: {date_list(missing)}")
    return df


def date_list(dates):
    """날짜들을 '2018-01-10' 같은 글자 리스트로 바꾼다 (화면 출력용)."""
    result = []
    for d in dates:
        result.append(d.date().isoformat())
    return result


# ======================================================================
# ACS C16001 (미국 인구의 가정 내 사용 언어)
# ======================================================================
def find_acs_file():
    """data/raw/ 에서 ACS C16001 파일을 찾는다 (ACS_2017_C16001.csv 또는 ACSDT1Y2017.C16001*.csv)."""
    candidates = sorted(RAW_DIR.glob("ACS*C16001*.csv"))
    if len(candidates) == 0:
        raise FileNotFoundError("data/raw/ 에 ACS C16001 CSV가 없습니다.")
    return candidates[0]


def to_int(text):
    """'41,017,620' 또는 '±115,992' 같은 글자를 정수로 바꾼다."""
    text = str(text).replace(",", "").replace("±", "").strip()
    return int(text)


def preprocess_acs():
    """ACS 2017 C16001(가정 내 사용 언어, 5세 이상)을 language_group / english_ability로 나눈다.

    원본은 들여쓰기(앞쪽 공백 수)로 계층을 표현한다.
      'Total:'                                     → 들여쓰기 0: 전체 합계
          'Spanish:'                               → 들여쓰기 4: 언어 그룹(합계)
              'Speak English "very well"'          → 그보다 깊음: 그 그룹 안의 영어 능력
              'Speak English less than "very well"'
    """
    raw = pd.read_csv(find_acs_file(), encoding="utf-8-sig")
    raw.columns = ["label", "estimate", "moe"]

    rows = []
    group = None
    for _, r in raw.iterrows():
        # 들여쓰기는 일반 공백이 아니라 '줄바꿈 없는 공백'(\xa0)으로 되어 있어서 일반 공백으로 바꿈
        label = str(r["label"]).replace("\xa0", " ")
        indent = len(label) - len(label.lstrip(" "))     # 앞쪽 공백 수
        name = label.strip().rstrip(":")
        if indent == 0:                      # 'Total:'
            group = "Total"
            ability = "total"
        elif indent == 4:                    # 언어 그룹 줄
            group = name
            ability = "total"
            if name == "Speak only English":
                group = "English only"
        else:                                # 영어 능력 줄 (group은 바로 위 언어 그룹 그대로)
            if "less than" in name:
                ability = "less_than_very_well"
            else:
                ability = "very_well"
        rows.append({"language_group": group, "english_ability": ability,
                     "estimate": to_int(r["estimate"]), "moe": to_int(r["moe"])})
    acs = pd.DataFrame(rows)

    is_total_row = acs["language_group"] == "Total"
    is_group_row = (acs["english_ability"] == "total") & ~is_total_row
    is_lep_row = acs["english_ability"] == "less_than_very_well"   # 영어가 서툰 인구 행

    total_pop = acs[is_total_row]["estimate"].iloc[0]              # 5세 이상 전체 인구
    lep = acs[is_lep_row]
    total_lep = lep["estimate"].sum()                              # 영어가 서툰 인구 합계

    groups = acs[is_group_row].copy()
    lep_by_group = lep.set_index("language_group")["estimate"]     # 그룹 이름 → 영어 서툰 인구
    groups["lep"] = groups["language_group"].map(lep_by_group).fillna(0).astype(int)
    groups["share"] = groups["estimate"] / total_pop          # 5세 이상 인구 대비 비중
    groups["share_lep"] = groups["lep"] / total_lep           # 영어가 서툰 인구 대비 비중
    print(f"[ACS] 5세 이상 인구 {total_pop:,}명, 영어가 서툰 인구 {total_lep:,}명, "
          f"언어 그룹 {len(groups) - 1}개(+English only)")

    # 원래 계층(긴 형식)도 함께 보존: share는 그룹 합계 행에만 채우고 나머지 행은 빈칸
    acs_long = acs.merge(groups[["language_group", "share", "share_lep"]],
                         on="language_group", how="left")
    acs_long.loc[acs_long["english_ability"] != "total", ["share", "share_lep"]] = None
    return acs_long


def acs_group_table(acs_long):
    """그룹 합계 행만 남긴 표 (language_group, estimate, moe, lep, share, share_lep)."""
    is_group_row = (acs_long["english_ability"] == "total") & (acs_long["language_group"] != "Total")
    g = acs_long[is_group_row].copy()
    lep_rows = acs_long[acs_long["english_ability"] == "less_than_very_well"]
    lep_by_group = lep_rows.set_index("language_group")["estimate"]
    g["lep"] = g["language_group"].map(lep_by_group).fillna(0).astype(int)
    return g[["language_group", "estimate", "moe", "lep", "share", "share_lep"]].reset_index(drop=True)


# ======================================================================
# 전체 실행
# ======================================================================
def run():
    """모든 전처리를 실행하고 data/processed/ 에 저장한다.
    반환: {"US": 미국 표, "CA": 캐나다 표, "ACS": 인구 표}"""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for cc in COUNTRIES:
        df = preprocess_videos(cc)
        path = PROCESSED_DIR / f"{cc}_clean.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  저장 → {path.relative_to(ROOT)}")
        out[cc] = df

    us_missing = find_missing_dates(out["US"]["trending_date"])
    ca_missing = find_missing_dates(out["CA"]["trending_date"])
    both_missing = us_missing.intersection(ca_missing)        # 두 나라 모두 빠진 날
    print(f"[공통] 두 나라 모두 빠진 날짜 {len(both_missing)}일: {date_list(both_missing)}")

    acs = preprocess_acs()
    acs.to_csv(PROCESSED_DIR / "acs_2017_c16001_clean.csv", index=False, encoding="utf-8-sig")
    print("  저장 → data/processed/acs_2017_c16001_clean.csv")
    out["ACS"] = acs
    return out


def load_clean(country):
    """저장된 정제 데이터를 날짜 형식을 살려서 읽는다."""
    df = pd.read_csv(PROCESSED_DIR / f"{country}_clean.csv", encoding="utf-8-sig",
                     dtype={"video_id": str},
                     parse_dates=["trending_date", "publish_time_local", "publish_date_local"])
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True)
    return df


if __name__ == "__main__":
    run()
