"""목록 구조 지표와 가설 1·2·3 검증.

- 영상 단위 표: 첫 진입일, 트렌딩 일수(목록에 등장한 날짜 수), 트렌딩 일수 구간
- 날짜 단위 표: 목록 크기, 신규 진입 수, 전날 목록과 겹치는 비율, 외국어 영상 비중
"""
import numpy as np
import pandas as pd

from .language import lang_display_name, lang_to_group

# 트렌딩 일수 구간: [1,2) [2,3) [3,4) [4,5) [5,10) [10,∞)  →  1일, 2일, 3일, 4일, 5~9일, 10일+
DAY_BINS = [1, 2, 3, 4, 5, 10, np.inf]
BIN_LABELS = ["1일", "2일", "3일", "4일", "5~9일", "10일+"]


def days_to_bin(days):
    """트렌딩 일수를 구간 이름으로 바꾼다.  예) 7 → '5~9일'
    (pd.cut은 숫자를 구간으로 나누는 함수. right=False는 '왼쪽 끝 포함, 오른쪽 끝 제외')"""
    return pd.cut(days, bins=DAY_BINS, labels=BIN_LABELS, right=False)


def video_table(df, lang_videos):
    """영상 단위 표: 첫 진입일, 마지막 등장일, 트렌딩 일수 + 언어 정보."""
    dates_by_video = df.groupby("video_id")["trending_date"]   # 영상별로 등장한 날짜들
    stats = pd.DataFrame({
        "first_date": dates_by_video.min(),
        "last_date": dates_by_video.max(),
        "trending_days": dates_by_video.nunique(),   # 목록에 등장한 날짜 수 (연속이 아니어도 셈)
    }).reset_index()
    v = lang_videos.merge(stats, on="video_id", how="left")   # video_id 기준으로 두 표를 합침
    v["days_bin"] = days_to_bin(v["trending_days"])
    v["first_month"] = v["first_date"].dt.to_period("M").astype(str)   # 예) '2018-01'
    return v


def daily_table(df, videos):
    """날짜 단위 표.
    - list_size    : 그날 목록에 있는 영상 수
    - new_entries  : 전날 목록에 없던 영상 수 (전날 목록이 없는 날은 NaN)
    - first_entries: 처음으로 트렌딩에 오른 영상 수
    - overlap_prev : 오늘 목록 중 전날에도 있던 영상의 비율 (전날 목록이 없는 날은 NaN)
    - foreign_share: 오늘 목록 중 외국어 영상 비중"""
    # video_id로 값을 찾아볼 수 있는 표.  예) is_foreign["abc123"] → True
    is_foreign = videos.set_index("video_id")["is_foreign"]
    first_date = videos.set_index("video_id")["first_date"]

    # 날짜 → 그날 목록에 있던 video_id의 집합(set)
    lists = df.groupby("trending_date")["video_id"].apply(set)
    after_gap = df.groupby("trending_date")["after_gap"].first()

    rows = []
    prev_date = None
    prev_set = None
    for date, today in lists.items():
        # 바로 전날의 목록이 있는지
        has_prev = prev_date is not None and (date - prev_date).days == 1

        # 오늘 처음으로 트렌딩에 오른 영상 수, 외국어 영상 수
        n_first = 0
        n_foreign = 0
        for video in today:
            if first_date[video] == date:
                n_first += 1
            if is_foreign[video]:
                n_foreign += 1

        if has_prev:
            n_new = len(today - prev_set)         # 집합 빼기: 오늘에는 있고 전날에는 없는 영상
            n_stayed = len(today & prev_set)      # 교집합: 오늘과 전날 모두 있는 영상
            overlap = n_stayed / len(today)
        else:
            n_new = np.nan
            overlap = np.nan

        rows.append({
            "trending_date": date,
            "list_size": len(today),
            "new_entries": n_new,
            "first_entries": n_first,
            "overlap_prev": overlap,
            "foreign_share": n_foreign / len(today),
            "after_gap": bool(after_gap[date]) or not has_prev,
        })
        prev_date = date
        prev_set = today
    return pd.DataFrame(rows)


def structure_summary(daily, videos):
    """가설 1: 나라별 목록 구조 요약. 신규 진입 관련 평균은 전날 목록이 있는 날만 사용."""
    rows = []
    for cc in daily:
        d = daily[cc]
        v = videos[cc]
        ok = d[~d["after_gap"]]                      # 전날 목록이 있는 날만
        one_day = v[v["trending_days"] == 1]         # 하루만 머문 영상
        multi_day = v[v["trending_days"] > 1]        # 이틀 이상 머문 영상
        rows.append({
            "country": cc,
            "days_collected": len(d),
            "days_with_prev": len(ok),
            "mean_list_size": d["list_size"].mean(),
            "mean_new_entries": ok["new_entries"].mean(),
            "mean_first_entries": ok["first_entries"].mean(),
            "mean_overlap_prev": ok["overlap_prev"].mean(),
            "unique_videos": len(v),
            "mean_trending_days": v["trending_days"].mean(),
            "share_one_day_videos": (v["trending_days"] == 1).mean(),
            "foreign_share_videos": v["is_foreign"].mean(),
            "foreign_share_rows": d["foreign_share"].mean(),
            "foreign_share_one_day": one_day["is_foreign"].mean(),
            "foreign_share_multi_day": multi_day["is_foreign"].mean(),
            "nonlatin_share_videos": (v["lang_rule"] == "script").mean(),
            "unknown_share_videos": (v["title_lang"] == "unknown").mean(),
        })
    return pd.DataFrame(rows)


def wilson_ci(k, n, z=1.96):
    """비율 k/n의 95% 신뢰구간 (윌슨 방법).
    표본이 작거나 비율이 0에 가까울 때도 구간이 0 아래로 내려가지 않아 안정적이다.
    반환: (하한, 상한)"""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def foreign_by_bin(videos, col="is_foreign"):
    """가설 2: 트렌딩 일수 구간별 외국어 비중을 나라별로 비교 (신규 자리 수를 통제한 비교).
    col: 외국어 여부를 나타내는 컬럼 이름"""
    rows = []
    for cc in videos:
        v = videos[cc]
        for b in BIN_LABELS:
            sub = v[v["days_bin"] == b]
            k = int(sub[col].sum())        # 외국어 영상 수
            n = len(sub)                   # 전체 영상 수
            low, high = wilson_ci(k, n)
            if n > 0:
                share = k / n
            else:
                share = np.nan
            rows.append({"country": cc, "days_bin": b, "n_videos": n, "n_foreign": k,
                         "foreign_share": share, "ci_low": low, "ci_high": high})
    out = pd.DataFrame(rows)

    # 구간별로 '캐나다 비중 ÷ 미국 비중'을 계산해 붙인다
    # pivot: 행 = 구간, 열 = 나라, 값 = 외국어 비중 인 표로 모양을 바꾼다
    table = out.pivot(index="days_bin", columns="country", values="foreign_share")
    ratio = table["CA"] / table["US"]
    out["ratio_CA_over_US"] = out["days_bin"].map(ratio)
    return out


def standardized_foreign_share(videos, behavior, structure):
    """직접표준화: behavior 나라의 '구간별 외국어 비율'을 structure 나라의 '트렌딩 일수 분포'로 가중평균.
    예) behavior=US, structure=CA → "미국 시청 행태가 캐나다 목록 구조를 만나면 외국어 비중은?" """
    v_behavior = videos[behavior]
    v_structure = videos[structure]
    rate = v_behavior.groupby("days_bin", observed=False)["is_foreign"].mean()   # 구간별 외국어 비율
    weight = v_structure["days_bin"].value_counts(normalize=True)               # 구간별 영상 비중
    return float((rate * weight).sum())          # 같은 구간끼리 곱해서 더함


def period_stability(videos):
    """기간 안정성: 첫 진입 월별 영상 수, 평균 트렌딩 일수, 외국어 비중,
    그리고 짧게 머문 영상(1~4일)과 오래 머문 영상(5일+) 각각의 외국어 비중."""
    rows = []
    for cc in videos:
        v = videos[cc]
        for month, sub in v.groupby("first_month"):     # 첫 진입 월별로 나눠서
            short = sub[sub["trending_days"] <= 4]
            long = sub[sub["trending_days"] >= 5]
            rows.append({
                "country": cc, "first_month": month, "n_videos": len(sub),
                "mean_trending_days": sub["trending_days"].mean(),
                "share_one_day": (sub["trending_days"] == 1).mean(),
                "foreign_share": sub["is_foreign"].mean(),
                "n_short": len(short), "foreign_share_short": short["is_foreign"].mean(),
                "n_long": len(long), "foreign_share_long": long["is_foreign"].mean(),
            })
    return pd.DataFrame(rows)


def ca_language_composition(ca_videos):
    """가설 3: 캐나다 외국어 영상의 언어 구성 (불어 vs 이민자 공동체 언어)."""
    foreign = ca_videos[ca_videos["is_foreign"]]
    counts = foreign["title_lang"].value_counts()          # 언어별 영상 수 (많은 순)
    comp = pd.DataFrame({"title_lang": counts.index, "n_videos": counts.values})
    comp["share_of_foreign"] = comp["n_videos"] / len(foreign)
    comp["language_ko"] = comp["title_lang"].map(lang_display_name)
    comp["lang_group"] = comp["title_lang"].map(lang_to_group)
    comp["type"] = "이민자·기타 언어"
    comp.loc[comp["title_lang"] == "fr", "type"] = "공용어(불어)"
    mean_days = foreign.groupby("title_lang")["trending_days"].mean()   # 언어별 평균 트렌딩 일수
    comp["mean_trending_days"] = comp["title_lang"].map(mean_days)
    return comp


def top_channels_by_language(videos, n=3):
    """언어별로 외국어 영상이 많은 채널 상위 n개 (외국어 영상이 어떤 채널에서 오는지 확인용)."""
    foreign = videos[videos["is_foreign"]]
    counts = foreign.groupby(["title_lang", "channel_title"]).size()    # (언어, 채널)별 영상 수
    counts = counts.rename("n_videos").reset_index()
    counts = counts.sort_values(["title_lang", "n_videos"], ascending=[True, False])
    return counts.groupby("title_lang").head(n)          # 언어마다 위에서 n개씩
