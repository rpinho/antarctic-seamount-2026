"""Stage-2 positive and negative controls (v1 sets). Out-of-sample tests live in controls_v2.py."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from analyzer import OceanDatasets, analyze_candidate, wrap_lon_180
from catalog_utils import CatalogMatcher, great_circle_km
from global_scan import compute_coarse_background, quick_1m_morphology
from verify_candidates import _point_in_poly_rings, load_gmrt_swath_index

ROOT_DIR = Path(__file__).resolve().parent


def build_controls():
    pos_controls = [
        # 4 Classic named SCUFN edge-case benchmarks (expected edge behavior on arcs/ridges)
        ("POS_Axial_Seamount_Caldera", -130.008, 45.955, "edge_ridge_caldera", np.nan, np.nan, np.nan),
        ("POS_Havre_Caldera", -179.05, -31.11, "edge_arc_caldera", np.nan, np.nan, np.nan),
        ("POS_Brothers_Caldera", 179.06, -34.88, "edge_arc_caldera", np.nan, np.nan, np.nan),
        ("POS_Davidson_Ridge_Seamt", -122.7167, 35.7167, "edge_elongated_ridge", np.nan, np.nan, np.nan),
    ]

    # Pre-specified unbiased Gevorgian et al. (2023) smtdata_739 benchmark suite (N = 33):
    # 13 originally cached benchmarks (including the 3 failures) + 20 deterministic random (seed=42)
    # tall abyssal seamounts (actual_height >= 1000 m, base_depth <= -2000 m).
    xl = pd.read_excel(ROOT_DIR / "data_catalogs/gevorgian2023/SIO_Seamounts/Methods/smtdata_739.xlsx")
    orig13 = [
        "SIO-00842", "SIO-00847", "SIO-00848", "SIO-00881",
        "SIO-00926", "SIO-01053", "SIO-01127",
        "SIO-01169", "SIO-02112", "SIO-02854", "SIO-04571", "SIO-04802", "SIO-04812",
    ]
    rand20 = (
        xl[(xl["actual_height"] >= 1000.0) & (xl["base_depth"] <= -2000.0) & (~xl["seamount_name"].isin(orig13))]
        .sample(n=20, random_state=42)["seamount_name"]
        .tolist()
    )
    for nm in orig13 + rand20:
        row = xl[xl["seamount_name"] == nm].iloc[0]
        pos_controls.append((
            f"POS_{nm}",
            float(row["central_longitude"]),
            float(row["central_latitude"]),
            "gevorgian_abyssal_benchmark",
            float(row["actual_height"]),
            float(row["base_depth"]),
            float(row["Method2_radius"]),
            "orig13" if nm in orig13 else "rand20",
        ))

    # Fix 4-tuple edge entries with explicit group tag
    pos_out = [(*p, "edge4") for p in pos_controls[:4]] + pos_controls[4:]
    pos_controls = pos_out

    neg_controls = [
        # 5 Flat Abyssal Plains
        ("NEG_Hatteras_Abyssal_Plain", -70.50, 29.00, "flat_abyssal_plain"),
        ("NEG_Madeira_Abyssal_Plain", -23.00, 31.00, "flat_abyssal_plain"),
        ("NEG_Porcupine_Abyssal_Plain", -16.00, 49.00, "flat_abyssal_plain"),
        ("NEG_Sohm_Abyssal_Plain", -55.00, 36.00, "flat_abyssal_plain"),
        ("NEG_Central_Pacific_Plain", -155.00, 10.00, "flat_abyssal_plain"),
        # 11 Structural Ridges, Fracture Zones, Trench Walls, Swath Steps, Flank Sub-peaks, & Seam Artifacts
        ("NEG_South_Sandwich_TrenchWall", -29.01, -55.04, "trench_wall_artifact"),
        ("NEG_South_Georgia_Ridge", -38.54, -53.31, "ridge_scarp"),
        ("NEG_Drake_LowVGG_Bump", -91.41, -57.91, "low_vgg_seam_or_hill"),
        ("NEG_SE_Pacific_LowVGG_Spike", -134.72, -53.19, "low_vgg_seam_or_hill"),
        ("NEG_Pac_SeamStep_159W_28S", -159.97, -27.91, "trackline_seam_step"),
        ("NEG_Pac_SeamStep_150W_19S", -150.22, -19.36, "trackline_seam_step"),
        ("NEG_MidAtlantic_Ridge_Spur", -45.00, 23.50, "mid_ocean_ridge_spur"),
        ("NEG_Romanche_FZ_Crest", -17.09, 0.44, "fracture_zone_ridge"),
        ("NEG_SwathEdge_DatumStep", -168.685, 23.981, "swath_edge_datum_step"),
        ("NEG_Hawaii_Moat_Flank", -154.677, 19.190, "island_moat_negative_vgg"),
        ("NEG_Cook_Corridor_Subpeak", -161.244, -19.731, "flank_subpeak"),
    ]
    return pos_controls, neg_controls


def main():
    ds = OceanDatasets(use_opendap=True)
    cm = CatalogMatcher()
    pos_controls, neg_controls = build_controls()

    rows = []
    print("=== POSITIVE CONTROLS (33 GEVORGIAN + 4 NAMED EDGE BENCHMARKS) ===")
    for name, lon, lat, subtype, ref_h, ref_base, ref_r, cgroup in pos_controls:
        cut = ds.fetch_cutout(lon, lat, half_km=65.0)
        res = analyze_candidate(cut, peak_search_km=6.0)
        cat = cm.inspect_point(res.get("peak_lon", lon), res.get("peak_lat", lat))
        row = {
            "control_id": name,
            "kind": "POS",
            "subtype": subtype,
            "control_group": cgroup,
            "seed_lon": lon,
            "seed_lat": lat,
            "ref_height_m": ref_h,
            "ref_base_m": ref_base,
            "ref_radius_km": ref_r,
        }
        row.update(res)
        # Omit free-text SCUFN proper nouns from benchmark CSV (numeric distances/flags retained)
        for _k in ("scufn_name", "scufn_any_name", "scufn_any_poly_name"):
            cat.pop(_k, None)
        row.update({f"cat_{k}": v for k, v in cat.items()})
        rows.append(row)
        print(
            f"  {name:28s} | pass={str(res['pass_all']):5s} ({res['reject_reason']}) | "
            f"H={res.get('height_m', 0):5.0f}m (ref={ref_h if np.isfinite(ref_h) else 0:5.0f}) | "
            f"SNR={res.get('snr', 0):5.1f} AR={res.get('aspect_ratio', 0):.2f} VGG={res.get('vgg_peak_E', 0):5.1f}E"
        )

    print("\n=== NEGATIVE CONTROLS (16 PLAINS, RIDGES, FRACTURE ZONES, SEAM/SWATH STEPS, & FLANKS) ===")
    for name, lon, lat, subtype in neg_controls:
        cut = ds.fetch_cutout(lon, lat, half_km=65.0)
        res = analyze_candidate(cut, peak_search_km=6.0)
        row = {
            "control_id": name,
            "kind": "NEG",
            "subtype": subtype,
            "control_group": "neg16",
            "seed_lon": lon,
            "seed_lat": lat,
            "ref_height_m": np.nan,
            "ref_base_m": np.nan,
            "ref_radius_km": np.nan,
        }
        row.update(res)
        rows.append(row)
        print(
            f"  {name:28s} | pass={str(res['pass_all']):5s} ({res['reject_reason']}) | "
            f"H={res.get('height_m', 0):5.0f}m H_mb={res.get('height_mb_only_m', 0):5.0f}m | "
            f"SNR={res.get('snr', 0):5.1f} AR={res.get('aspect_ratio', 0):.2f} VGG={res.get('vgg_peak_E', 0):5.1f}E"
        )

    df = pd.DataFrame(rows)
    df.to_csv(ROOT_DIR / "controls_validation.csv", index=False)

    gev = df[df["subtype"] == "gevorgian_abyssal_benchmark"]
    gev_orig = gev[gev["control_group"] == "orig13"]
    gev_rand = gev[gev["control_group"] == "rand20"]
    edge = df[df["subtype"].str.startswith("edge_")]
    neg = df[df["kind"] == "NEG"]
    gev_pass = gev[gev["pass_all"] == True]
    rand_pass = gev_rand[gev_rand["pass_all"] == True]
    errs = gev_pass["height_m"] - gev_pass["ref_height_m"]
    r_errs = rand_pass["height_m"] - rand_pass["ref_height_m"]

    print(
        f"\nSUMMARY: GEVORGIAN STAGE2 = {len(gev_pass)}/{len(gev)} ({100*len(gev_pass)/len(gev):.1f}%), "
        f"MAE = {errs.abs().mean():.1f} m, RMSE = {np.sqrt((errs**2).mean()):.1f} m | "
        f"ORIG13(dev) = {(gev_orig['pass_all']==True).sum()}/{len(gev_orig)} | "
        f"RAND20 = {len(rand_pass)}/{len(gev_rand)} (MAE={r_errs.abs().mean():.1f} m, RMSE={np.sqrt((r_errs**2).mean()):.1f} m) | "
        f"EDGE REJECTED = {(edge['pass_all']==False).sum()}/{len(edge)} | "
        f"NEG TARGETED (in-sample) FP = {neg['pass_all'].sum()}/{len(neg)}"
    )


if __name__ == "__main__":
    main()
