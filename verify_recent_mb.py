"""Channel 2 Stage 2/3 Verification across 5-catalog-novel 2024-2026 multibeam corridor peaks."""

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


def _worker(chunk):
    ds = OceanDatasets(use_opendap=True)
    out = []
    failed = []
    for row in chunk:
        lo, la = float(row["lon"]), float(row["lat"])
        try:
            try:
                cut = ds.fetch_cutout(lo, la, half_km=65.0)
            except Exception:
                cut = ds.fetch_cutout(lo, la, half_km=65.0)  # one retry
            res = analyze_candidate(cut, peak_search_km=6.0)
            if res.get("pass_all", False):
                res["stratum"] = "S0_GEBCO2026_15s_MB_2024_2026"
                out.append(res)
        except Exception as exc:
            failed.append([lo, la, str(exc)[:120]])
            print(f"  [WARN] Ch2 seed ({lo:.4f}, {la:.4f}) failed: {exc}", flush=True)
    return out, failed


def main():
    t0 = time.time()
    cm = CatalogMatcher()
    df = pd.read_csv(ROOT_DIR / "stage1_recent_mb_candidates.csv")
    sub = df[
        (df["coarse_rel_m"] >= 950)
        & (df["peak_elev_m"] <= -500)
        & (df["coarse_bg_m"] <= -2500)
    ].copy()
    d_gev, i_gev, d_kw, _, d_sc, _, d_y20, _, d_y11s, _ = cm.batch_min_distances(sub["lon"].values, sub["lat"].values)
    d_y11tk, _ = cm.batch_tall_knoll_distances(sub["lon"].values, sub["lat"].values)
    gev_rad = cm.gev["radius_km"].values[i_gev]
    keep = (d_gev >= np.maximum(25.0, 1.5 * gev_rad)) & (d_kw >= 25.0) & (d_sc >= 25.0) & (d_y20 >= 25.0) & (d_y11s >= 25.0) & (d_y11tk >= 25.0)
    sub = sub[keep].copy()
    sub["score_seed"] = sub["coarse_rel_m"]
    ded = deduplicate_seeds(sub, radius_km=15.0)
    print(f"Checking all {len(ded)} deduplicated 5-cat novel 2024-2026 multibeam seeds...")

    rows_dict = ded.to_dict("records")
    chunks = [rows_dict[i::4] for i in range(4)]
    raw_pass = []
    failed_seeds = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(_worker, ch) for ch in chunks]):
            out_ch, nf = fut.result()
            raw_pass.extend(out_ch)
            failed_seeds.extend(nf)

    n_exact_scufn_lt25 = sum(
        1 for _, sr in ded.iterrows()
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
    print(f"Channel 2 Stage 2 novel survivors before dedup: {len(df_pass)}")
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
    df_out.to_csv(ROOT_DIR / "candidates_verified_recent_mb.csv", index=False)
    sum_path = ROOT_DIR / "stage1_summary.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    summary["ch2_catalog_prefiltered_peaks"] = int(len(df))
    summary["ch2_seeds_evaluated"] = int(len(ded))
    summary["ch2_seeds_failed"] = int(len(failed_seeds))
    summary["ch2_seeds_failed_list"] = failed_seeds
    summary["ch2_seeds_exact_scufn_lt25"] = int(n_exact_scufn_lt25)
    summary["ch2_survivors"] = int(len(df_out))
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved candidates_verified_recent_mb.csv with {len(df_out)} candidates in {time.time()-t0:.1f}s (failed={len(failed_seeds)}, exact_scufn_lt25={n_exact_scufn_lt25})")


if __name__ == "__main__":
    main()
