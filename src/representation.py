"""대표성 지수 = (목록 내 해당 언어 영상 비중) ÷ (인구 내 해당 언어 사용자 비중).

- 지수 1  : 인구 비중만큼 목록에 오름
- 지수 > 1: 인구 비중보다 많이 오름 (과대 대표)
- 지수 < 1: 인구 비중보다 적게 오름 (과소 대표)

두 가지 기준
- 전체 기준(share): 영상 비중 = 그룹 영상 ÷ 판별된 전체 영상,   인구 비중 = 그룹 사용자 ÷ 5세 이상 인구
- 영어가 서툰 인구 기준(share_lep):
    US: 영상 비중 = 그룹 영상 ÷ 비영어 영상,   인구 비중 = 그룹의 영어 서툰 인구 ÷ 영어 서툰 인구 전체
    CA: 영상 비중 = 그룹 영상 ÷ 비공용어(영어·불어 외) 영상,
        인구 비중 = 그룹의 '영어·불어 모두 못함' 인구 ÷ '영어·불어 모두 못함' 인구 전체

인구 자료
- US: ACS 2017 1년 추정 C16001 (가정 내 사용 언어, 5세 이상)
- CA: Statistics Canada 2021 Census 98-10-0193-01 (가정에서 가장 자주 쓰는 언어 × 첫 공용어),
      'Canada' 전체 행만 추출, 전체 연령 − 0~4세 = 5세 이상으로 맞춤
"""
import argparse
import csv
from pathlib import Path

import pandas as pd

from .language import (ACS_GROUPS, ARABIC, CHINESE, FRENCH, GERMANIC, KOREAN, OTHER,
                       OTHER_ASIAN, OTHER_INDO_EUROPEAN, SLAVIC, SPANISH, TAGALOG, VIETNAMESE)

ROOT = Path(__file__).resolve().parent.parent      # 프로젝트 폴더
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
STATCAN_EXTRACT = RAW_DIR / "statcan_2021_98100193_canada.csv"

# StatCan 원본의 컬럼 이름 (첫 공용어: 전체 / 영어·불어 모두 아님)
COL_TOTAL = "First official language spoken (5):Total - First official language spoken[1]"
COL_NEITHER = "First official language spoken (5):Neither English nor French[5]"


# ======================================================================
# StatCan 원본(8GB)에서 Canada 행만 추출 — 처음 한 번만 직접 실행하면 된다
#   python -m src.representation --extract-statcan <DATA_CSV> <META_CSV>
# ======================================================================
def read_language_parents(meta_csv):
    """메타데이터 파일에서 언어 항목의 부모 번호를 읽는다.  반환: {항목 번호: 부모 번호}
    (메타데이터는 여러 표가 이어 붙은 형식이라, csv 모듈로 한 줄씩 읽으면서 '차원 4'(언어) 행만 고른다)"""
    parent = {}
    with open(meta_csv, encoding="utf-8-sig", newline="") as f:
        in_members = False
        for row in csv.reader(f):
            if row[:2] == ["Dimension ID", "Member Name"]:     # 구성원 표가 시작되는 줄
                in_members = True
                continue
            if in_members and len(row) >= 5 and row[0] == "4":
                member_id = int(row[3])
                if row[4] != "":
                    parent[member_id] = int(row[4])
                else:
                    parent[member_id] = 0                   # 부모가 없음(최상위)
    return parent


def extract_statcan_canada(big_csv, meta_csv, out_path=STATCAN_EXTRACT):
    """8GB짜리 98-10-0193-01 원본에서 'Canada' 전체·성별 전체·(전체 연령, 0~4세) 행만 뽑아 작은 CSV로 저장.
    원본이 너무 커서 20만 행씩 나눠 읽는다. 원본은 지역 순서로 정렬되어 있어 Canada 행이 끝나면 멈춘다."""
    parts = []
    for chunk in pd.read_csv(big_csv, chunksize=200_000, encoding="utf-8-sig", dtype=str):
        canada = chunk[chunk["GEO"] == "Canada"]
        parts.append(canada)
        if len(canada) < len(chunk):        # 이 덩어리에 다른 지역이 섞이기 시작함 → 끝
            break
    raw = pd.concat(parts)
    is_total_gender = raw["Gender (3)"] == "Total - Gender"
    is_needed_age = raw["Age (15A)"].isin(["Total - Age", "0 to 4 years"])
    raw = raw[is_total_gender & is_needed_age]

    parent = read_language_parents(meta_csv)

    # Coordinate의 마지막 숫자가 언어 항목 번호  예) "1.1.1.25" → 25
    raw["member_id"] = raw["Coordinate"].str.split(".").str[-1].astype(int)
    rows = []
    for member_id, sub in raw.groupby("member_id"):
        by_age = sub.set_index("Age (15A)")
        rows.append({
            "member_id": member_id,
            "parent_id": parent.get(member_id, 0),
            "language": sub["Language spoken most often at home (331)"].iloc[0],
            "pop_all_ages": int(by_age.loc["Total - Age", COL_TOTAL]),
            "pop_0_4": int(by_age.loc["0 to 4 years", COL_TOTAL]),
            "neither_all_ages": int(by_age.loc["Total - Age", COL_NEITHER]),
            "neither_0_4": int(by_age.loc["0 to 4 years", COL_NEITHER]),
        })
    out = pd.DataFrame(rows).sort_values("member_id")
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[StatCan] Canada 행 {len(out)}개 언어 항목 추출 → {out_path.relative_to(ROOT)}")
    return out


# ======================================================================
# StatCan 언어 → ACS 그룹
# ======================================================================
# StatCan 언어(또는 그 상위 분류) 이름 → ACS 그룹.
# 언어 자기 자신부터 상위 분류로 올라가면서 처음으로 이 표에 있는 이름의 그룹을 쓴다.
STATCAN_TO_ACS = {
    "English": "English",
    "French": FRENCH, "Haitian Creole": FRENCH,
    "Spanish": SPANISH,
    "High German languages": GERMANIC, "Low Saxon-Low Franconian languages": GERMANIC,
    "Frisian": GERMANIC,
    "Slavic languages": SLAVIC,
    "Korean": KOREAN,
    "Chinese languages": CHINESE,
    "Vietnamese": VIETNAMESE,
    "Tagalog (Pilipino, Filipino)": TAGALOG,
    "Arabic": ARABIC,
    "Indo-European languages": OTHER_INDO_EUROPEAN,   # 위에서 걸리지 않은 나머지 인도유럽어
    "Japanese": OTHER_ASIAN, "Mongolian": OTHER_ASIAN, "Dravidian languages": OTHER_ASIAN,
    "Austro-Asiatic languages": OTHER_ASIAN, "Austronesian languages": OTHER_ASIAN,
    "Tai-Kadai languages": OTHER_ASIAN, "Sino-Tibetan languages": OTHER_ASIAN,
    "Hmong-Mien languages": OTHER_ASIAN,
}


def ancestor_names(member_id, name, parent):
    """언어 항목 자신과 상위 분류들의 이름 목록 (자기 자신부터 위로).
    예) 'Punjabi' → ['Punjabi', 'Indo-Iranian languages', 'Indo-European languages', ..., 'Single responses', ...]
    name: {번호: 이름},  parent: {번호: 부모 번호}"""
    chain = []
    while member_id in name:
        chain.append(name[member_id])
        member_id = parent.get(member_id, 0)
    return chain


def chain_to_group(chain):
    """이름 목록에서 처음으로 STATCAN_TO_ACS에 있는 이름의 그룹. 없으면 '기타 언어'."""
    for language_name in chain:
        if language_name in STATCAN_TO_ACS:
            return STATCAN_TO_ACS[language_name]
    return OTHER


def statcan_groups(ext):
    """단일 응답의 가장 하위 언어 항목만 골라 ACS 그룹으로 다시 분류하고 5세 이상 인구로 합산한다.
    반환: (그룹 표, 화면에 보여 줄 설명 문장)"""
    ext = ext.copy()
    ext["pop_5plus"] = ext["pop_all_ages"] - ext["pop_0_4"]               # 5세 이상 = 전체 − 0~4세
    ext["neither_5plus"] = ext["neither_all_ages"] - ext["neither_0_4"]

    # 번호 → 이름, 번호 → 부모 번호 사전
    name = {}
    parent = {}
    for _, row in ext.iterrows():
        name[row["member_id"]] = row["language"]
        parent[row["member_id"]] = row["parent_id"]

    # 1번 항목이 전체 합계
    total_row = ext[ext["member_id"] == 1]
    total_5plus = int(total_row["pop_5plus"].iloc[0])
    total_neither = int(total_row["neither_5plus"].iloc[0])

    # 가장 하위 항목 = 다른 항목의 부모가 아닌 항목
    has_child = set(ext["parent_id"])
    leaves = ext[~ext["member_id"].isin(has_child)].copy()

    groups = []
    keep = []
    for _, row in leaves.iterrows():
        chain = ancestor_names(row["member_id"], name, parent)
        keep.append("Single responses" in chain)      # 복수 응답은 제외
        groups.append(chain_to_group(chain))
    leaves["language_group"] = groups
    leaves = leaves[keep]

    g = leaves.groupby("language_group")[["pop_5plus", "neither_5plus"]].sum().reset_index()
    g["share"] = g["pop_5plus"] / total_5plus
    g["share_lep"] = g["neither_5plus"] / total_neither

    multi = ext.loc[ext["language"] == "Multiple responses", "pop_5plus"].iloc[0]
    note = (f"5세 이상 {total_5plus:,}명 기준. 복수 응답 {multi:,}명({multi / total_5plus:.1%})은 "
            "어느 그룹에도 넣지 않았다(분모에는 포함).")
    g = g.rename(columns={"pop_5plus": "estimate", "neither_5plus": "lep"})
    return g, note


def load_population(country, acs_groups=None):
    """나라별 인구 언어 그룹 표 (language_group, estimate, lep, share, share_lep).
    CA 자료 파일이 없으면 None."""
    if country == "US":
        g = acs_groups.copy()
        g["language_group"] = g["language_group"].replace({"English only": "English"})
        return g[["language_group", "estimate", "lep", "share", "share_lep"]]

    if not STATCAN_EXTRACT.exists():
        print("[StatCan] 추출 파일이 없어 CA 대표성 지수를 생략합니다.")
        return None
    g, note = statcan_groups(pd.read_csv(STATCAN_EXTRACT, encoding="utf-8-sig"))
    print(f"[StatCan] {note}")
    return g


# ======================================================================
# 대표성 지수
# ======================================================================
def representation_index(videos, pop, country):
    """언어 그룹별 대표성 지수 표.
    index_all = (그룹 영상 ÷ 판별된 전체 영상) ÷ share
    index_lep = (그룹 영상 ÷ 비영어 영상[CA는 비공용어 영상]) ÷ share_lep"""
    known = videos[videos["lang_group"] != "Unknown"]      # 판별 불가는 뺌
    counts = known["lang_group"].value_counts()            # 그룹 → 영상 수

    # '영어가 서툰 인구' 기준에서 비교 대상이 되는 외국어 영상
    if country == "US":
        lep_base = known[known["lang_group"] != "English"]
    else:  # 캐나다는 영어·불어가 공용어이므로 둘 다 뺀다
        lep_base = known[~known["lang_group"].isin(["English", FRENCH])]
    lep_counts = lep_base["lang_group"].value_counts()

    t = pop.copy()
    t["n_videos"] = t["language_group"].map(counts).fillna(0).astype(int)
    t["video_share"] = t["n_videos"] / len(known)
    t["index_all"] = t["video_share"] / t["share"]
    t["video_share_lep"] = t["language_group"].map(lep_counts).fillna(0) / max(len(lep_base), 1)
    # 인구 비중이 0인 그룹은 나눌 수 없으므로 빈칸(NaN)
    t["index_lep"] = t["video_share_lep"] / t["share_lep"].where(t["share_lep"] > 0)
    if country == "CA":   # 불어 사용자는 정의상 '영어·불어 모두 못함'에 들 수 없음
        t.loc[t["language_group"] == FRENCH, ["video_share_lep", "index_lep"]] = float("nan")
    t.insert(0, "country", country)        # 맨 앞에 country 컬럼 추가

    # English, Spanish, French, ... 순서(ACS 순서)로 정렬
    order = ["English"] + ACS_GROUPS
    rank = {}                              # 그룹 이름 → 순번  예) {"English": 0, "Spanish": 1, ...}
    for i in range(len(order)):
        rank[order[i]] = i
    t["order"] = t["language_group"].map(rank)
    t = t.sort_values("order").drop(columns="order")
    return t.reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="StatCan 98-10-0193-01 원본에서 Canada 행만 추출")
    ap.add_argument("--extract-statcan", nargs=2, metavar=("DATA_CSV", "META_CSV"), type=Path,
                    help="예: ../98100193-eng/98100193.csv ../98100193-eng/98100193_MetaData.csv")
    args = ap.parse_args()
    if args.extract_statcan:
        extract_statcan_canada(args.extract_statcan[0], args.extract_statcan[1])
    table, note = statcan_groups(pd.read_csv(STATCAN_EXTRACT, encoding="utf-8-sig"))
    print(note)
    print(table.to_string())
