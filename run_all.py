"""전체 분석을 한 번에 실행한다.

    python run_all.py              # 전처리 → 언어 판별 → 구조 분석 → 대표성 지수 → 시뮬레이터 → 그래프 → summary.md
    python run_all.py --no-cache   # 언어 판별 캐시를 무시하고 처음부터 다시 판별 (약 5분)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import language, preprocess, representation, simulate, structure

ROOT = Path(__file__).resolve().parent      # 프로젝트 폴더
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
COUNTRIES = ["US", "CA"]


def save(df, name, folder=RESULTS):
    """표를 CSV로 저장한다 (엑셀에서 한글이 깨지지 않도록 utf-8-sig)."""
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / name, index=False, encoding="utf-8-sig")


def step_language_and_structure(clean, use_cache):
    """언어 판별 → 영상 단위 표·날짜 단위 표 만들기.
    반환: (videos, daily)  각각 {"US": 표, "CA": 표}"""
    videos = {}
    daily = {}
    for cc in COUNTRIES:
        print(f"[{cc}] 제목 언어 판별")
        titles = language.video_titles(clean[cc])
        lang = language.add_language_columns(titles, use_cache)
        videos[cc] = structure.video_table(clean[cc], lang)
        daily[cc] = structure.daily_table(clean[cc], videos[cc])
        save(videos[cc], f"{cc}_videos.csv", PROCESSED)
        save(daily[cc], f"{cc}_daily.csv", PROCESSED)
        foreign = videos[cc]["is_foreign"].mean()
        unknown = (videos[cc]["title_lang"] == "unknown").mean()
        print(f"  영상 {len(videos[cc]):,}개, 외국어 {foreign:.1%}, 판별 불가 {unknown:.1%}")
    return videos, daily


def load_video_tables():
    """저장된 영상 단위 표를 읽는다 (Streamlit 데모에서 사용)."""
    out = {}
    for cc in COUNTRIES:
        v = pd.read_csv(PROCESSED / f"{cc}_videos.csv", encoding="utf-8-sig",
                        parse_dates=["first_date", "last_date"], keep_default_na=False,
                        na_values={"trending_days": [""]})
        # CSV에서 읽으면 True/False가 글자로 들어오므로 다시 True/False 값으로 바꾼다
        v["is_foreign"] = v["is_foreign"].astype(str) == "True"
        v["is_french"] = v["is_french"].astype(str) == "True"
        v["days_bin"] = structure.days_to_bin(v["trending_days"])
        out[cc] = v
    return out


def step_hypotheses(videos, daily):
    """가설 1·2·3과 기간 안정성 표를 만들고 저장한다."""
    out = {}
    out["structure"] = structure.structure_summary(daily, videos)
    out["by_bin"] = structure.foreign_by_bin(videos)

    # CA는 불어를 뺀 '비공용어' 기준으로도 비교 (불어는 캐나다 공용어)
    us = videos["US"].copy()
    ca = videos["CA"].copy()
    us["is_nonofficial"] = us["is_foreign"]
    ca["is_nonofficial"] = ca["is_foreign"] & ~ca["is_french"]
    out["by_bin_nonofficial"] = structure.foreign_by_bin({"US": us, "CA": ca}, col="is_nonofficial")

    out["period"] = structure.period_stability(videos)
    out["ca_composition"] = structure.ca_language_composition(videos["CA"])
    out["top_channels_CA"] = structure.top_channels_by_language(videos["CA"])

    # 직접표준화: (행태 나라, 구조 나라) 네 가지 조합
    rows = []
    for behavior in COUNTRIES:
        for struct in COUNTRIES:
            share = structure.standardized_foreign_share(videos, behavior, struct)
            rows.append({"behavior": behavior, "structure": struct, "foreign_share": share})
    out["standardized"] = pd.DataFrame(rows)

    for name in out:
        if name == "structure":
            save(out[name], "structure_summary.csv")
        else:
            save(out[name], f"{name}.csv")
    print("[가설] 결과 표 저장 (results/structure_summary.csv, by_bin.csv, period.csv, ca_composition.csv 등)")
    return out


def step_validation(videos):
    """언어 판별 정확도 검증용 표본을 저장하고, 라벨이 채워져 있으면 정확도를 계산한다."""
    rows = []
    for cc in COUNTRIES:
        path = language.make_validation_sample(videos[cc], cc)
        acc = language.evaluate_accuracy(path)
        if acc is not None:
            acc["country"] = cc
            rows.append(acc)
            print(f"  [{cc}] 라벨 {acc['n_labeled']}개 — 언어 일치율 {acc['lang_accuracy']:.1%}, "
                  f"외국어 여부 일치율 {acc['foreign_accuracy']:.1%}")
    acc_df = pd.DataFrame(rows)
    if len(acc_df) > 0:
        # country 컬럼을 맨 앞으로
        columns = ["country"]
        for c in acc_df.columns:
            if c != "country":
                columns.append(c)
        acc_df = acc_df[columns]
        save(acc_df, "lang_accuracy.csv")
    return acc_df


def step_representation(videos, acs_long):
    """나라별 대표성 지수 표를 만들고 저장한다."""
    acs_groups = preprocess.acs_group_table(acs_long)
    tables = []
    for cc in COUNTRIES:
        pop = representation.load_population(cc, acs_groups)
        if pop is not None:
            tables.append(representation.representation_index(videos[cc], pop, cc))
    rep = pd.concat(tables, ignore_index=True)
    save(rep, "representation_index.csv")
    print("[대표성] results/representation_index.csv 저장")
    return rep


def step_simulation(videos):
    """분포 비교 → 분포 선택 → 시나리오 곡선·분해표."""
    # 1) 어떤 트렌딩 일수 분포가 실제 데이터에 가장 잘 맞는지 비교해서 고른다
    rate_tables = simulate.make_rate_tables(videos)
    fit = simulate.compare_distributions(videos, rate_tables)
    save(fit, "sim_distribution_fit.csv")
    method, scores = simulate.choose_method(fit)
    rounded = {}
    for m in scores:
        rounded[m] = round(float(scores[m]), 3)
    print(f"[시뮬레이터] 분포 적합도(총변동거리 평균): {rounded} → '{method}' 사용")

    # 2) 고른 분포로 시뮬레이터를 만들고 결과 표를 저장한다
    sim = simulate.make_simulator(videos, method)
    rate_list = []
    for cc in sim["rate_tables"]:
        t = sim["rate_tables"][cc].copy()
        t["country"] = cc
        rate_list.append(t)
    rates = pd.concat(rate_list)
    save(rates, "sim_rate_by_bin.csv")

    curve = simulate.curve(sim, np.arange(20, 151))      # N = 20, 21, ..., 150
    save(curve, "sim_curve.csv")

    dec_videos = simulate.decomposition(sim, "videos")
    dec_rows = simulate.decomposition(sim, "rows")
    dec = dec_videos.merge(dec_rows, on="항목")           # 두 기준을 옆으로 붙인 표
    save(dec, "sim_decomposition.csv")
    print(dec.to_string(index=False))
    return {"simulator": sim, "sim_method": method, "sim_fit": fit, "sim_curve": curve,
            "sim_decomposition": dec, "sim_rates": rates}


def run_pipeline(use_cache=True, make_outputs=True):
    """전체 분석 실행. 결과를 모두 담은 사전을 돌려준다."""
    start = time.time()
    pre = preprocess.run()
    clean = {"US": pre["US"], "CA": pre["CA"]}
    videos, daily = step_language_and_structure(clean, use_cache)
    hyp = step_hypotheses(videos, daily)
    acc = step_validation(videos)
    rep = step_representation(videos, pre["ACS"])
    sim_results = step_simulation(videos)

    res = {"clean": clean, "videos": videos, "daily": daily, "hyp": hyp, "acc": acc, "rep": rep}
    res.update(sim_results)          # simulator, sim_method, sim_curve 등을 res에 추가

    if make_outputs:
        from src import figures, report
        figures.make_all(res, FIGURES)
        report.write_summary(res, RESULTS / "summary.md")
    print(f"완료 ({time.time() - start:.0f}초)")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true", help="언어 판별 캐시를 쓰지 않고 다시 판별")
    ap.add_argument("--no-outputs", action="store_true", help="그래프와 summary.md를 만들지 않음")
    args = ap.parse_args()
    run_pipeline(use_cache=not args.no_cache, make_outputs=not args.no_outputs)
