"""Channel 1 Stage 2/3 Verification across 5-catalog-novel GMRT, direct-sounding, and SWOT-VGG strata."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import numpy as np
import pandas as pd
import xarray as xr
from analyzer import OceanDatasets, analyze_candidate
from catalog_utils import CatalogMatcher, great_circle_km
from verify_candidates import (
    GEBCO_2022_URL, GEBCO_2024_URL, check_temporal_same_window, deduplicate_seeds,
)

ROOT_DIR = Path(__file__).resolve().parent


def build_stratified_seeds(cm):
    df_gm = pd.read_csv(ROOT_DIR / "stage1_gmrt_intersect.csv")
    d_gev, i_gev, d_kw, _, d_sc, _, d_y20, _, d_y11s, _ = cm.batch_min_distances(df_gm["lon"].values, df_gm["lat"].values)
    d_y11tk, _ = cm.batch_tall_knoll_distances(df_gm["lon"].values, df_gm["lat"].values)
    gev_rad = cm.gev["radius_km"].values[i_gev]
    keep_gm = (d_gev >= np.maximum(25.0, 1.5 * gev_rad)) & (d_kw >= 25.0) & (d_sc >= 25.0) & (d_y20 >= 25.0) & (d_y11s >= 25.0) & (d_y11tk >= 25.0)
    df_gm5 = df_gm[keep_gm].copy()

    seeds = []
    s1 = df_gm5[df_gm5["max_cruise_yr"] >= 2022].copy()
    s1["stratum"] = "S1_recent_GMRT_2022_2026"
    s1["score_seed"] = s1["height_1m_m"] + 2000.0
    seeds.append(s1[["lon", "lat", "stratum", "score_seed"]])

    s2 = df_gm5[
        (df_gm5["max_cruise_yr"] < 2022)
        & (df_gm5["peak_1m_m"] <= -1000)
        & (df_gm5["bg_1m_m"] <= -2500)
        & (df_gm5["ar_1m"] <= 2.1)
        & (df_gm5["n_drop8_55"] >= 7)
    ].copy()
    s2["stratum"] = "S2_GMRT_deep_abyssal"
    s2["score_seed"] = s2["height_1m_m"] + 1000.0
    seeds.append(s2[["lon", "lat", "stratum", "score_seed"]])

    df_g = pd.read_csv(ROOT_DIR / "stage1_global_candidates.csv")
    d_gev, i_gev, d_kw, _, d_sc, _, d_y20, _, d_y11s, _ = cm.batch_min_distances(df_g["lon"].values, df_g["lat"].values)
    d_y11tk, _ = cm.batch_tall_knoll_distances(df_g["lon"].values, df_g["lat"].values)
    gev_rad = cm.gev["radius_km"].values[i_gev]
    keep_g = (d_gev >= np.maximum(25.0, 1.5 * gev_rad)) & (d_kw >= 25.0) & (d_sc >= 25.0) & (d_y20 >= 25.0) & (d_y11s >= 25.0) & (d_y11tk >= 25.0)
    df_g5 = df_g[keep_g].copy()

    # Complete uncapped evaluation across all qualifying Stage 1 SID-verified & VGG-verified deep-abyssal peaks
    s3 = (
        df_g5[
            (df_g5["sid_15s_frac"] >= 0.30)
            & (df_g5["height_1m_m"] >= 1000)
            & (df_g5["peak_1m_m"] <= -1000)
            & (df_g5["bg_1m_m"] <= -2500)
            & (df_g5["ar_1m"] <= 2.10)
            & (df_g5["n_drop8_55"] >= 7)
        ]
        .sort_values("height_1m_m", ascending=False)
        .copy()
    )
    s3["stratum"] = "S3_SID_deep_abyssal"
    s3["score_seed"] = s3["height_1m_m"] + 500.0
    seeds.append(s3[["lon", "lat", "stratum", "score_seed"]])

    s4 = (
        df_g5[
            (df_g5["vgg_peak_E"] >= 15.0)
            & (df_g5["height_1m_m"] >= 1000)
            & (df_g5["peak_1m_m"] <= -1000)
            & (df_g5["bg_1m_m"] <= -2500)
            & (df_g5["ar_1m"] <= 2.10)
            & (df_g5["n_drop8_55"] >= 7)
        ]
        .sort_values(["vgg_peak_E", "height_1m_m"], ascending=[False, False])
        .copy()
    )
    s4["stratum"] = "S4_VGG34_SWOT_abyssal"
    s4["score_seed"] = s4["height_1m_m"]
    seeds.append(s4[["lon", "lat", "stratum", "score_seed"]])

    merged = deduplicate_seeds(pd.concat(seeds, ignore_index=True), radius_km=15.0)
    print("Stratified uncapped 5-cat + tall-knoll seeds:", len(merged), merged["stratum"].value_counts().to_dict())
    return merged


def _worker(chunk):
    ds = OceanDatasets(use_opendap=True)
    out = []
    failed = []
    for row in chunk:
        lo, la, st = float(row["lon"]), float(row["lat"]), row["stratum"]
        try:
            try:
                cut = ds.fetch_cutout(lo, la, half_km=65.0)
            except Exception:
                cut = ds.fetch_cutout(lo, la, half_km=65.0)  # one retry
            res = analyze_candidate(cut, peak_search_km=6.0)
            if res.get("pass_all", False):
                res["stratum"] = st
                out.append(res)
        except Exception as exc:
            failed.append([lo, la, str(exc)[:120]])
            print(f"  [WARN] Ch1 seed ({lo:.4f}, {la:.4f}) failed: {exc}", flush=True)
    return out, failed


def main():
    t0 = time.time()
    cm = CatalogMatcher()
    seeds = build_stratified_seeds(cm)

    rows_dict = seeds.to_dict("records")
    chunks = [rows_dict[i::4] for i in range(4)]
    raw_pass = []
    failed_seeds = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(_worker, ch) for ch in chunks]):
            out_ch, nf = fut.result()
            raw_pass.extend(out_ch)
            failed_seeds.extend(nf)

    n_exact_scufn_lt25 = sum(
        1 for _, sr in seeds.iterrows()
        if cm.inspect_point(float(sr["lon"]), float(sr["lat"]))["dist_scufn_km"] < 25.0
    )

    results = []
    for res in raw_pass:
        plo, pla = res["peak_lon"], res["peak_lat"]
        cat = cm.inspect_point(plo, pla)
        if cat["inside_scufn_poly"] or cat["dist_scufn_km"] < 25.0:
            continue
        if cat["gev_min_15r_margin_km"] < 0.0:
            continue
        if cat["dist_kw_km"] < 25.0:
            continue
        if cat["inside_y20_base"] or cat["dist_y20_km"] < 25.0:
            continue
        if cat["dist_y11_smt_km"] < 25.0 or cat["dist_y11_tall_knoll_km"] < 25.0:
            continue
        row_out = dict(res)
        row_out.update({f"cat_{k}": v for k, v in cat.items()})
        results.append(row_out)

    df_pass = pd.DataFrame(results)
    print(f"Channel 1 Stage 2 novel survivors before dedup: {len(df_pass)}")
    if len(df_pass) == 0:
        raise RuntimeError("no survivors")

    df_pass = df_pass.sort_values(["height_m", "snr"], ascending=[False, False]).reset_index(drop=True)
    kept = []
    for _, r in df_pass.iterrows():
        if any(great_circle_km(r["peak_lon"], r["peak_lat"], k["peak_lon"], k["peak_lat"]) < 25.0 for k in kept):
            continue
        kept.append(r)
    df_pass = pd.DataFrame(kept).reset_index(drop=True)

    ds22 = xr.open_dataset(GEBCO_2022_URL, engine="netcdf4")["elevation"]
    ds24 = xr.open_dataset(GEBCO_2024_URL, engine="netcdf4")["elevation"]
    enriched = []
    for _, r in df_pass.iterrows():
        rd = r.to_dict()
        try:
            rd.update(check_temporal_same_window(float(r["peak_lon"]), float(r["peak_lat"]), float(r["peak_elev_m"]), ds22, ds24, radius_km=6.0))
        except Exception as exc:  # explicit: downstream tiering refuses NaN history
            raise RuntimeError(f"GEBCO 2022/2024 history fetch failed at ({r['peak_lon']}, {r['peak_lat']}): {exc}")
        enriched.append(rd)

    df_out = pd.DataFrame(enriched)
    df_out.to_csv(ROOT_DIR / "candidates_verified_stratified.csv", index=False)
    sum_path = ROOT_DIR / "stage1_summary.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    summary["ch1_seeds_evaluated"] = int(len(seeds))
    summary["ch1_seeds_failed"] = int(len(failed_seeds))
    summary["ch1_seeds_failed_list"] = failed_seeds
    summary["ch1_seeds_exact_scufn_lt25"] = int(n_exact_scufn_lt25)
    summary["ch1_survivors"] = int(len(df_out))
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved candidates_verified_stratified.csv with {len(df_out)} candidates in {time.time()-t0:.1f}s (failed={len(failed_seeds)}, exact_scufn_lt25={n_exact_scufn_lt25})")


if __name__ == "__main__":
    main()
