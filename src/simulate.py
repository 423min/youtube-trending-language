"""목록 구조 시뮬레이터.

질문: "미국의 하루 신규 진입 자리가 캐나다만큼 많았다면, 미국 목록의 외국어 비중은 얼마나 올라갔을까?"

  이는 유튜브 알고리즘을 재현한 것이 아니다. 실제 데이터에서 계산한
  '트렌딩 일수별 외국어 비율'을 고정해 두고, 목록 구조(하루 신규 자리 수)만 바꿨을 때의
  기대값을 계산하는 '가정 시나리오'다.

계산 방법
1. 나라별로 트렌딩 일수 구간 b에 따른 외국어 비율 r(b)를 실제 데이터에서 구한다.
   (영상이 적은 긴 구간은 이웃 구간과 합친다)
2. 목록 크기 L=200이 고정이고 하루 신규 자리가 N이면, 평균 트렌딩 일수는 약 L/N이다.
   이 평균을 갖는 트렌딩 일수 분포 p_N(d)를 만든다.
   - p_N(d) = "영상이 d일 동안 머물 확률"   (d = 1, 2, ..., 60)
3. 기대 외국어 비중
   - 고유 영상 기준   : Σ p_N(d) · r(d)
   - 하루 목록(행) 기준: Σ p_N(d) · d · r(d) / Σ p_N(d) · d   (오래 머무는 영상이 자리를 더 많이 차지)
4. 시나리오 A "구조만 변경"         : 미국의 r(b) + N 변경
   시나리오 B "구조 + 시청 행태 변경": 캐나다의 r(b) + N 변경

이 파일의 '시뮬레이터'는 계산에 필요한 값들을 모아 둔 딕셔너리다.
"""
from math import lgamma

import numpy as np
import pandas as pd

LIST_SIZE = 200      # 하루 목록 크기 (실제 평균 약 200)
MAX_DAYS = 60        # 분포를 계산할 최대 트렌딩 일수
DAYS = np.arange(1, MAX_DAYS + 1)     # [1, 2, 3, ..., 60]
BIN_STARTS = [1, 2, 3, 4, 5, 10]      # 트렌딩 일수 구간의 시작 일수 → 1, 2, 3, 4, 5~9, 10+
METHODS = ["geometric", "negbin", "interpolate"]   # 비교해 볼 분포 종류
DISCLAIMER = ("이 시뮬레이터는 유튜브 알고리즘을 재현한 것이 아니라, 실제 데이터의 "
              "'트렌딩 일수별 외국어 비율'을 바탕으로 목록 구조만 바꿔 본 가정 시나리오입니다.")


# ======================================================================
# 1. r(b): 트렌딩 일수 구간별 외국어 비율
# ======================================================================
def bin_label(start, end):
    """구간 [start, end)의 이름.  예) (1, 2) → '1일',  (5, 10) → '5~9일',  (10, inf) → '10일+'"""
    if end == start + 1:
        return f"{int(start)}일"
    if np.isinf(end):
        return f"{int(start)}일+"
    return f"{int(start)}~{int(end) - 1}일"


def merge_sparse_bins(videos, bins, min_videos=100, col="is_foreign"):
    """트렌딩 일수 구간별 영상 수와 외국어 비율 r 을 표로 만든다.
    영상이 min_videos개 미만인 구간은 긴 쪽부터 바로 앞 구간과 합친다.
    bins: 구간 시작 일수 목록 (예: [1, 2, 3, 4, 5, 10] → 1, 2, 3, 4, 5~9, 10+)"""
    starts = list(bins)

    # 작은 구간이 없어질 때까지 반복
    while True:
        edges = starts + [np.inf]
        cut = pd.cut(videos["trending_days"], bins=edges, right=False)
        n_per_bin = cut.value_counts(sort=False).to_numpy()       # 구간별 영상 수
        small = []                                                # 영상이 적은 구간 번호
        for i in range(1, len(starts)):                           # 첫 구간(1일)은 합치지 않음
            if n_per_bin[i] < min_videos:
                small.append(i)
        if len(small) == 0:
            break
        starts.pop(small[-1])   # 가장 긴 쪽의 작은 구간을 없애서 앞 구간과 합침

    # 최종 구간별로 표 만들기
    edges = starts + [np.inf]
    rows = []
    for i in range(len(starts)):
        start = edges[i]
        end = edges[i + 1]
        sub = videos[(videos["trending_days"] >= start) & (videos["trending_days"] < end)]
        rows.append({"bin": bin_label(start, end), "start": int(start), "end": end,
                     "n_videos": len(sub), "n_foreign": int(sub[col].sum()),
                     "r": sub[col].mean()})
    return pd.DataFrame(rows)


def make_rate_tables(videos, min_videos=100, col="is_foreign"):
    """나라별 r(b) 표.  반환: {"US": 표, "CA": 표}"""
    tables = {}
    for cc in videos:
        tables[cc] = merge_sparse_bins(videos[cc], BIN_STARTS, min_videos, col)
    return tables


def r_by_day(rate_table):
    """구간별 비율 r(b)를 일수 d=1..60 각각의 값 r(d)로 펼친다.
    예) '5~9일' 구간의 r이 0.1이면 r(5)=r(6)=...=r(9)=0.1"""
    r = np.zeros(len(DAYS))
    for _, row in rate_table.iterrows():
        in_bin = (DAYS >= row["start"]) & (DAYS < row["end"])    # 이 구간에 속하는 날들
        r[in_bin] = row["r"]
    return r


# ======================================================================
# 2. p_N(d): 트렌딩 일수 분포 ("영상이 d일 머물 확률")
# ======================================================================
def empirical_pmf(videos):
    """실제 데이터의 트렌딩 일수 분포 (d = 1..60, 60일이 넘는 값은 60일 칸에 모음)."""
    days = videos["trending_days"].clip(upper=MAX_DAYS)
    share = days.value_counts(normalize=True)                 # 일수별 비율
    return share.reindex(DAYS, fill_value=0).to_numpy()       # 1~60일 순서로, 없는 날은 0


def geometric_pmf(mean_days):
    """기하분포: 매일 같은 확률 q(= 1/평균)로 목록에서 빠진다고 가정.
    d일 머물 확률 = (d-1일 동안 안 빠짐) × (d일째 빠짐) = (1-q)^(d-1) × q"""
    q = 1 / max(mean_days, 1.0001)
    p = q * (1 - q) ** (DAYS - 1)
    return p / p.sum()          # 합이 1이 되도록 맞춤 (60일에서 잘렸으므로)


def shifted_negbin_pmf(mean_days, k):
    """1 + 음이항분포 (평균 mean_days, 형태모수 k).
    - k가 클수록 평균 근처에 몰린다. k=1이면 기하분포와 같다.
    - 미국처럼 '며칠 머무는 것이 보통'인 분포를 표현할 수 있다.
    x = 트렌딩 일수 - 1 (= 0, 1, 2, ...)일 때 음이항분포 확률은
        P(x) = Γ(x+k) / (Γ(k)·x!) × (k/(k+μ))^k × (μ/(k+μ))^x
    숫자가 너무 커지지 않도록 로그를 취해서 계산한 뒤 exp로 되돌린다. (lgamma = log Γ)"""
    mu = max(mean_days - 1, 1e-6)              # x의 평균
    log_a = k * np.log(k / (k + mu))           # log (k/(k+μ))^k
    log_b = np.log(mu / (k + mu))              # log (μ/(k+μ))
    probs = []
    for x in range(MAX_DAYS):                  # x = 0, 1, ..., 59
        log_p = (lgamma(x + k) - lgamma(k) - lgamma(x + 1)) + log_a + x * log_b
        probs.append(np.exp(log_p))
    p = np.array(probs)
    return p / p.sum()


def fit_negbin_k(videos):
    """음이항분포의 형태모수 k를 데이터에서 추정한다 (적률법).
    음이항분포는 분산 = μ + μ²/k  이므로  k = μ² / (분산 - μ)."""
    x = videos["trending_days"] - 1
    mu = x.mean()
    var = x.var()
    if var > mu:
        return float(mu**2 / (var - mu))
    return 50.0                    # 분산이 평균보다 작으면 k를 크게(평균 근처에 몰림)


def bin_probs(pmf, bins):
    """일수별 확률을 구간별 확률로 묶는다. bins: start, end 컬럼이 있는 표"""
    result = []
    for _, row in bins.iterrows():
        in_bin = (DAYS >= row["start"]) & (DAYS < row["end"])
        result.append(pmf[in_bin].sum())
    return np.array(result)


def total_variation(p, q):
    """두 분포가 얼마나 다른지 (총변동거리): 0 = 같음, 1 = 전혀 겹치지 않음."""
    return 0.5 * float(np.abs(p - q).sum())


def make_duration_model(videos, method="negbin"):
    """하루 신규 자리 N → 트렌딩 일수 분포를 만드는 데 필요한 값들을 딕셔너리로 모은다.
    method
    - "geometric"   : 기하분포
    - "negbin"      : 이동 음이항분포. 형태모수 k는 US·CA 실제값 사이를 평균 일수에 맞춰 보간
                      (두 나라 범위 밖은 가까운 나라 값 그대로)
    - "interpolate" : 실제 US·CA 분포를 평균이 맞도록 섞음
                      (두 나라 사이 범위에서만 정확, 범위 밖은 가까운 나라 분포를 그대로 씀)"""
    model = {"method": method, "emp": {}, "mean": {}, "k": {}}
    for cc in videos:
        v = videos[cc]
        model["emp"][cc] = empirical_pmf(v)                       # 실제 분포
        model["mean"][cc] = float(v["trending_days"].mean())      # 실제 평균 트렌딩 일수
        model["k"][cc] = fit_negbin_k(v)                          # 음이항 형태모수
    return model


def mean_days_for(n_new):
    """하루 신규 자리가 n_new개일 때의 평균 트렌딩 일수 (= 목록 크기 ÷ 신규 자리)."""
    return LIST_SIZE / n_new


def n_effective(model, cc):
    """실제 평균 트렌딩 일수에 해당하는 신규 자리 수 N (= 목록 크기 ÷ 평균 일수)."""
    return LIST_SIZE / model["mean"][cc]


def duration_pmf(model, n_new):
    """하루 신규 자리가 n_new개일 때의 트렌딩 일수 분포 p_N(d)."""
    m = mean_days_for(n_new)
    method = model["method"]
    if method == "geometric":
        return geometric_pmf(m)

    ca_mean = model["mean"]["CA"]     # 캐나다 평균 (짧음)
    us_mean = model["mean"]["US"]     # 미국 평균 (김)

    if method == "negbin":
        # m이 캐나다 평균(0)과 미국 평균(1) 사이 어디쯤인지를 0~1 값 w로 나타낸다 (로그 눈금 기준)
        w = (np.log(m) - np.log(ca_mean)) / (np.log(us_mean) - np.log(ca_mean))
        w = min(max(w, 0.0), 1.0)     # 0보다 작으면 0, 1보다 크면 1로 자름
        # k도 로그 눈금에서 캐나다 k와 미국 k 사이를 w만큼 이동한 값으로 정한다
        log_k = (1 - w) * np.log(model["k"]["CA"]) + w * np.log(model["k"]["US"])
        return shifted_negbin_pmf(m, np.exp(log_k))

    if method == "interpolate":
        # 평균이 m이 되도록 두 나라 실제 분포를 a : (1-a) 비율로 섞는다
        a = (m - ca_mean) / (us_mean - ca_mean)
        a = min(max(a, 0.0), 1.0)
        return a * model["emp"]["US"] + (1 - a) * model["emp"]["CA"]

    raise ValueError(f"알 수 없는 method: {method}")


def compare_distributions(videos, rate_tables):
    """각 분포 가정이 실제 US·CA 트렌딩 일수 분포를 얼마나 잘 재현하는지 비교한다.
    - tv_bins: 일수 구간(1,2,3,4,5~9,10+) 분포 사이의 총변동거리 (작을수록 잘 맞음)
    - pred_foreign_videos: 그 분포로 계산한 기대 외국어 비중 (actual_foreign_videos와 비교)"""
    standard_bins = pd.DataFrame({"start": [1, 2, 3, 4, 5, 10], "end": [2, 3, 4, 5, 10, np.inf]})
    rows = []
    for method in METHODS:
        model = make_duration_model(videos, method)
        for cc in ["US", "CA"]:
            n_eff = n_effective(model, cc)
            p = duration_pmf(model, n_eff)
            model_bins = bin_probs(p, standard_bins)
            actual_bins = bin_probs(model["emp"][cc], standard_bins)
            rows.append({
                "method": method, "country": cc, "N_effective": n_eff,
                "mean_days_actual": model["mean"][cc],
                "mean_days_model": float((p * DAYS).sum()),
                "tv_bins": total_variation(model_bins, actual_bins),
                "pred_foreign_videos": expected_shares(p, r_by_day(rate_tables[cc]))["videos"],
                "actual_foreign_videos": float(videos[cc]["is_foreign"].mean()),
            })
    return pd.DataFrame(rows)


def choose_method(fit):
    """compare_distributions 결과에서 두 나라 평균 총변동거리가 가장 작은 분포를 고른다.
    (interpolate는 두 나라 사이에서만 정의되므로 후보에서 제외)
    반환: (고른 분포 이름, {분포: 평균 총변동거리})"""
    scores = {}
    for method in METHODS:
        if method == "interpolate":
            continue
        rows = fit[fit["method"] == method]
        scores[method] = rows["tv_bins"].mean()
    best = min(scores, key=scores.get)       # 값이 가장 작은 키
    return best, scores


# ======================================================================
# 3. 기대 외국어 비중과 시나리오
# ======================================================================
def expected_shares(pmf, r):
    """고유 영상 기준과 하루 목록(행) 기준의 기대 외국어 비중."""
    videos_share = (pmf * r).sum()
    rows_share = (pmf * DAYS * r).sum() / (pmf * DAYS).sum()
    return {"videos": float(videos_share), "rows": float(rows_share)}


def make_simulator(videos, method="negbin", min_videos=100, col="is_foreign"):
    """시뮬레이터(계산에 필요한 값을 모은 딕셔너리)를 만든다.
    - "model"      : 트렌딩 일수 분포 모형 (make_duration_model)
    - "rate_tables": 나라별 r(b) 표
    - "r"          : 나라별 r(d) (일수별로 펼친 값)
    - "observed"   : 나라별 실제 값 {"N": 신규 자리, "videos": 외국어 비중, "rows": 하루 목록 기준 비중}"""
    sim = {}
    sim["model"] = make_duration_model(videos, method)
    sim["rate_tables"] = make_rate_tables(videos, min_videos, col)
    sim["r"] = {}
    sim["observed"] = {}
    for cc in videos:
        v = videos[cc]
        sim["r"][cc] = r_by_day(sim["rate_tables"][cc])
        # 하루 목록 기준: 영상마다 머문 일수만큼 가중치를 줌
        rows_share = (v[col] * v["trending_days"]).sum() / v["trending_days"].sum()
        sim["observed"][cc] = {"N": n_effective(sim["model"], cc),
                               "videos": float(v[col].mean()),
                               "rows": float(rows_share)}
    return sim


def scenario(sim, n_new, behavior):
    """behavior 나라의 r(d)와 신규 자리 n_new로 기대 외국어 비중 계산.
    behavior = "US" → 시나리오 A,  "CA" → 시나리오 B"""
    pmf = duration_pmf(sim["model"], n_new)
    return expected_shares(pmf, sim["r"][behavior])


def curve(sim, n_values):
    """여러 N 값에 대한 시나리오 A·B 결과 표 (그래프용)."""
    rows = []
    for n in n_values:
        a = scenario(sim, n, "US")
        b = scenario(sim, n, "CA")
        rows.append({"N": n, "mean_days": mean_days_for(n),
                     "A_videos": a["videos"], "A_rows": a["rows"],
                     "B_videos": b["videos"], "B_rows": b["rows"]})
    return pd.DataFrame(rows)


def decomposition(sim, basis="videos"):
    """US와 CA의 외국어 비중 차이를 '구조로 설명되는 부분'과 '설명되지 않는 부분(시청 행태)'으로 나눈다.
    구조 효과를 두 가지 순서로 계산한 뒤 평균을 낸다 (샤플리 분해).
    basis: "videos"(고유 영상 기준) 또는 "rows"(하루 목록 기준)"""
    n_us = sim["observed"]["US"]["N"]
    n_ca = sim["observed"]["CA"]["N"]
    a_us = scenario(sim, n_us, "US")[basis]     # 미국 행태, 미국 구조 (≈ 실제 미국)
    a_ca = scenario(sim, n_ca, "US")[basis]     # 미국 행태, 캐나다 구조
    b_us = scenario(sim, n_us, "CA")[basis]     # 캐나다 행태, 미국 구조
    b_ca = scenario(sim, n_ca, "CA")[basis]     # 캐나다 행태, 캐나다 구조 (≈ 실제 캐나다)
    obs_us = sim["observed"]["US"][basis]
    obs_ca = sim["observed"]["CA"][basis]

    gap_model = b_ca - a_us          # 모형상 두 나라 전체 차이
    struct_1 = a_ca - a_us           # 미국 행태를 고정하고 구조만 바꿨을 때의 변화
    struct_2 = b_ca - b_us           # 캐나다 행태를 고정하고 구조만 바꿨을 때의 변화
    struct = (struct_1 + struct_2) / 2
    behav = gap_model - struct
    if gap_model != 0:
        struct_ratio = struct / gap_model
    else:
        struct_ratio = np.nan

    rows = [
        (f"관측값 US (N≈{n_us:.0f})", obs_us),
        (f"관측값 CA (N≈{n_ca:.0f})", obs_ca),
        ("A: 미국 행태, N=US", a_us), ("A: 미국 행태, N=CA", a_ca),
        ("B: 캐나다 행태, N=US", b_us), ("B: 캐나다 행태, N=CA", b_ca),
        ("모형상 전체 차이 (B@CA − A@US)", gap_model),
        ("구조 효과 ① 미국 행태 고정 (A@CA − A@US)", struct_1),
        ("구조 효과 ② 캐나다 행태 고정 (B@CA − B@US)", struct_2),
        ("구조로 설명되는 차이 (①② 평균)", struct),
        ("설명되지 않는 차이 = 시청 행태 (전체 − 구조)", behav),
        ("구조로 설명되는 비율", struct_ratio),
    ]
    if basis == "videos":
        value_name = "외국어 비중(고유 영상 기준)"
    else:
        value_name = "외국어 비중(하루 목록 기준)"
    return pd.DataFrame(rows, columns=["항목", value_name])
