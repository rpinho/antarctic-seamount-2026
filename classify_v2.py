"""Release-v2 classification: evidence tier x novelty class, computed from audit_all25.csv + literature_review.csv.

All thresholds are declared below; nothing is assigned by hand except the literature status, which comes from
literature_review.csv (one row per candidate; a source URL or DOI where one exists).

Outputs: catalog_v2.csv, results_v2.json (all counts used by README/REPORT/figures/verify_release.py)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from closure_v2 import CLOSURE_RMAX_KM, GMRT_GAP_FILL_KM

ROOT_DIR = Path(__file__).resolve().parent

# ---- evidence thresholds -------------------------------------------------------------------
GMRT_CORE_MIN = 0.50          # fraction of r<=5 km GMRT topo-mask cells with data
GMRT_SUMMIT_GAP_MAX_KM = 0.25  # nearest GMRT sounding to the GEBCO summit
GMRT_HEIGHT_MIN_M = 1000.0     # GMRT summit minus MEDIAN of r_base..22 km annulus
VGG_SUMMIT_MIN_E = 10.0        # curv_34.1 bilinear value at the summit
VGG_SUMMIT_SNR_MIN = 2.0       # (summit VGG - annulus median) / annulus MAD
VGG_OFFSET_MAX_KM = 8.0        # offset of r<=15 km VGG maximum from summit
CORE_TID11_MIN = 0.75          # fraction of r<=5 km GEBCO 2026 cells with TID=11 (corridor-only candidates)
SAME_HEIGHT_2022_M = 150.0     # |GEBCO2026 - GEBCO2022| summit difference counted as "already in GEBCO 2022"
RELOC_DELTA_M = 200.0          # relocation test applied to every |delta22| >= this
KNOLL_SEARCH_KM = 25.0        # every Y11 knoll (any height) within this is tested with the closure_v2.py saddle test
KNOLL_SEPARATE_RELIEF_M = 100.0  # knoll local max must rise >= this above its saddle with the summit to be separate
CLOSURE_MIN_M = 1000.0        # closed-contour relief within r <= 15 km (closure_v2.py): PLAUSIBLE needs it from all cells, ROBUST from GMRT data
MARGINAL_BAND_M = 50.0        # all-cell closure within this of CLOSURE_MIN_M (5 contour steps) is flagged threshold-marginal
NEAR_ROBUST_BAND_M = 100.0    # GMRT-imaged, not ROBUST, sounding closure within this below CLOSURE_MIN_M -> "near ROBUST"
GMRT_EDGE_CAVEAT_KM = 1.0     # GMRT summit closer than this to an unsounded cell (swath edge or gap) is flagged
KNOLL_SENSITIVE_BAND_M = 50.0  # knoll saddle relief within this of KNOLL_SEPARATE_RELIEF_M (either grid) is flagged
KNOLL_DEPTH_GAP_M = 500.0     # B: summit this much shallower than the knoll's catalog depth -> alternative reading flagged
CATALOG_CLEAR_KM = 25.0
EXCLUDE_LIT = {"PUBLISHED_EDIFICE", "SATELLITE_OF_NAMED_SEAMOUNT"}
PRIOR_MAPPED_LIT = {"REGIONALLY_MAPPED_PUBLISHED_SURVEY"}


def classify(df):
    out = df.copy()
    out["gmrt_imaged_summit"] = (
        (out.gmrt_mask_cov_core >= GMRT_CORE_MIN)
        & (out.gmrt_nearest_valid_km <= GMRT_SUMMIT_GAP_MAX_KM)
        & (out.gmrt_pure_height_med_m >= GMRT_HEIGHT_MIN_M)
    )
    out["summit_in_named_swath"] = out.peak_gmrt_cruises.fillna("NONE").astype(str).ne("NONE")
    out["summit_gravity_support"] = (out.vgg_summit_E >= VGG_SUMMIT_MIN_E) & (out.vgg_summit_snr >= VGG_SUMMIT_SNR_MIN)
    corridor_ok = (
        (out.peak_tid == 11)
        & (out.tid11_mb_core5_frac >= CORE_TID11_MIN)
        & out.summit_gravity_support
        & (out.vgg_offset_km <= VGG_OFFSET_MAX_KM)
    )
    out["closes_all"] = out.closed_relief_all_m >= CLOSURE_MIN_M
    out["closes_mb"] = out.mb_closed_relief_m >= CLOSURE_MIN_M
    out["closes_soundings"] = out.closed_relief_gmrt_fill_m >= CLOSURE_MIN_M
    robust = out.gmrt_imaged_summit & (out.summit_in_named_swath | out.summit_gravity_support) & out.closes_soundings
    plaus = (out.gmrt_imaged_summit | corridor_ok) & out.closes_all
    out["evidence_tier"] = np.where(robust, "ROBUST", np.where(plaus, "PLAUSIBLE", "WEAK"))
    reasons = []
    for _, r in out.iterrows():
        why = []
        if r.gmrt_imaged_summit:
            why.append("GMRT-imaged summit")
            why.append("named ship swath" if r.summit_in_named_swath else "contributed grid (no ship swath)")
        else:
            if r.gmrt_mask_cov_core <= 0:
                why.append("no GMRT data within 5 km (GEBCO TID=11 corridor only)")
            elif r.gmrt_nearest_valid_km > GMRT_SUMMIT_GAP_MAX_KM:
                why.append(f"summit in GMRT gap ({r.gmrt_nearest_valid_km:.2f} km)")
            else:
                why.append("partial GMRT")
            if r.tid11_mb_core5_frac < CORE_TID11_MIN:
                why.append(f"core TID=11 {r.tid11_mb_core5_frac:.2f} < {CORE_TID11_MIN}")
        why.append("summit gravity support" if r.summit_gravity_support else
                   f"weak summit gravity ({r.vgg_summit_E:.1f} E, SNR {r.vgg_summit_snr:.2f})")
        if r.vgg_offset_km > VGG_OFFSET_MAX_KM:
            why.append(f"VGG max {r.vgg_offset_km:.1f} km off")
        if not r.closes_all:
            why.append(f"closed-contour relief within {CLOSURE_RMAX_KM:.0f} km {r.closed_relief_all_m:.0f} m < {CLOSURE_MIN_M:.0f} m"
                       + (f" ({r.closed_relief_all_r40_m:.0f} m only if the closing contour may reach 40 km)"
                          if r.closed_relief_all_r40_m >= CLOSURE_MIN_M else ""))
        elif not r.closes_mb:
            why.append(f"multibeam-only closure {r.closed_relief_tid11_m:.0f} m (GEBCO TID=11 cells)"
                       + (f" / {r.closed_relief_gmrt_fill0_m:.0f} m (GMRT, unfilled)" if np.isfinite(r.closed_relief_gmrt_fill0_m) else "")
                       + f"; the >= {CLOSURE_MIN_M:.0f} m closure ({r.closed_relief_all_m:.0f} m) uses predicted/interpolated cells")
        if r.gmrt_imaged_summit and not r.closes_soundings:
            why.append(f"GMRT data close only {r.closed_relief_gmrt_fill_m:.0f} m (holes <= {GMRT_GAP_FILL_KM} km filled)")
        if np.isfinite(r.gmrt_summit_to_gap_km) and r.gmrt_mask_cov_core > 0 and r.gmrt_summit_to_gap_km < GMRT_EDGE_CAVEAT_KM:
            why.append(f"GMRT summit {r.gmrt_summit_to_gap_km:.2f} km from a sounding edge or gap")
        reasons.append("; ".join(why))
    out["evidence_reasons"] = reasons
    out["near_gmrt_edge"] = (out.gmrt_mask_cov_core > 0) & (out.gmrt_summit_to_gap_km < GMRT_EDGE_CAVEAT_KM)
    out["threshold_marginal"] = (out.closed_relief_all_m - CLOSURE_MIN_M).abs() <= MARGINAL_BAND_M
    out["gmrt_threshold_marginal"] = (out.closed_relief_gmrt_fill_m - CLOSURE_MIN_M).abs() <= MARGINAL_BAND_M
    out["near_robust"] = (out.gmrt_imaged_summit & (out.evidence_tier != "ROBUST")
                          & (out.closed_relief_gmrt_fill_m >= CLOSURE_MIN_M - NEAR_ROBUST_BAND_M)
                          & (out.closed_relief_gmrt_fill_m < CLOSURE_MIN_M))
    # A knoll counts as this edifice if it is on the edifice in GEBCO 2026 OR GEBCO 2022 (closure_v2.knoll_on_edifice_any).
    # knoll_class_flips_2022: the two grids disagree, so the "cataloged" call rests on one grid only.
    out["knoll_class_flips_2022"] = out.knoll_on_edifice.astype(bool) != out.knoll_on_edifice_2022.astype(bool)
    m26, m22 = out.knoll_min_relief_2026_m, out.knoll_min_relief_2022_m   # the knoll that decides the class
    out["knoll_class_grid_sensitive"] = (
        ((m26 - KNOLL_SEPARATE_RELIEF_M).abs() <= KNOLL_SENSITIVE_BAND_M)
        | ((m22 - KNOLL_SEPARATE_RELIEF_M).abs() <= KNOLL_SENSITIVE_BAND_M)
        | out.knoll_localization_sensitive.astype(bool))
    out["closure_needs_r40"] = (out.closed_relief_all_m < CLOSURE_MIN_M) & (out.closed_relief_all_r40_m >= CLOSURE_MIN_M)
    out["summit_above_knoll_depth_m"] = out.peak_elev_m - out.knoll_elev_m

    # ---- GEBCO history / relocation --------------------------------------------------------
    out["in_gebco2022_same_height"] = out.delta_2022_2026_m.abs() < SAME_HEIGHT_2022_M
    out["relocation_tested"] = out.delta_2022_2026_m.abs() >= RELOC_DELTA_M

    # ---- novelty ----------------------------------------------------------------------------
    other_min = out[["cat_dist_kw_km", "cat_dist_scufn_km", "cat_dist_y20_km", "cat_dist_y11_smt_km",
                     "cat_dist_y11_tall_knoll_km"]].min(axis=1)
    if (other_min < CATALOG_CLEAR_KM).any() or (out.cat_gev_min_15r_margin_km < 0).any():
        raise RuntimeError("a candidate violates the Stage-2 catalog clearance")
    nov = []
    for _, r in out.iterrows():
        if (r.cat_dist_y11_knoll_km < KNOLL_SEARCH_KM) != (r.n_knolls_25km > 0):
            raise RuntimeError(f"#{r.v1_rank}: knoll counts disagree between audit and closure tables")
        if r.n_knolls_25km == 0:
            nov.append("A_NO_CATALOG_ENTRY_25KM")
        elif r.knoll_on_edifice_any:
            nov.append("B_Y11_KNOLL_ON_THIS_EDIFICE")
        else:
            nov.append("C_Y11_KNOLL_SEPARATE_HIGH")
    out["novelty_class"] = nov

    grp = []
    for _, r in out.iterrows():
        if r.lit_status in EXCLUDE_LIT:
            grp.append("EXCLUDED_" + r.lit_status)
        elif r.novelty_class.startswith("B_"):
            grp.append("CATALOGED_KNOLL_REVISION")
        elif r.lit_status in PRIOR_MAPPED_LIT:
            grp.append("PREVIOUSLY_MAPPED_REGIONAL_SURVEY")
        else:
            grp.append("UNCATALOGED_" + r.evidence_tier)
    out["release_group"] = grp
    order = {"UNCATALOGED_ROBUST": 0, "UNCATALOGED_PLAUSIBLE": 1, "UNCATALOGED_WEAK": 2,
             "PREVIOUSLY_MAPPED_REGIONAL_SURVEY": 3, "CATALOGED_KNOLL_REVISION": 4}
    out["group_ord"] = out.release_group.map(lambda g: order.get(g, 9))
    return out.sort_values(["group_ord", "v1_rank"]).reset_index(drop=True)


def main():
    aud = pd.read_csv(ROOT_DIR / "audit_all25.csv")
    lit = pd.read_csv(ROOT_DIR / "literature_review_resolved.csv")
    if set(lit.v1_rank) != set(aud.v1_rank):
        raise RuntimeError("literature_review.csv must have exactly one row per candidate")
    clo = pd.read_csv(ROOT_DIR / "closure_v2.csv")
    if set(clo.v1_rank) != set(aud.v1_rank):
        raise RuntimeError("closure_v2.csv must have exactly one row per candidate")
    aud = aud.merge(clo, on="v1_rank", how="left")
    df = aud.merge(lit[["v1_rank", "lit_status", "dois", "urls", "note", "dois_resolved", "n_dois", "n_dois_resolved"]],
                   on="v1_rank", how="left")
    if (df.n_dois_resolved < df.n_dois).any():
        raise RuntimeError("an cited DOI did not resolve through Crossref")
    cat = classify(df)
    cat.to_csv(ROOT_DIR / "catalog_v2.csv", index=False)

    g = lambda name: sorted(int(x) for x in cat.loc[cat.release_group == name, "v1_rank"])
    res = {
        "n_candidates": int(len(cat)),
        "groups": {k: g(k) for k in sorted(cat.release_group.unique())},
        "evidence_tier": {k: sorted(int(x) for x in cat.loc[cat.evidence_tier == k, "v1_rank"]) for k in ("ROBUST", "PLAUSIBLE", "WEAK")},
        "novelty_class": {k: sorted(int(x) for x in cat.loc[cat.novelty_class == k, "v1_rank"]) for k in sorted(cat.novelty_class.unique())},
        "in_gebco2022_same_height": sorted(int(x) for x in cat.loc[cat.in_gebco2022_same_height, "v1_rank"]),
        "relocation_tested": {int(r.v1_rank): str(r.knoll_reloc_class) for _, r in cat[cat.relocation_tested].iterrows()},
        "summit_tid_history": {int(r.v1_rank): [int(r.summit_tid_2022), int(r.summit_tid_2024), int(r.summit_tid_2026)]
                               for _, r in cat.iterrows() if r.gmrt_mask_cov_core <= 0},
        "gmrt_height_median_bg_range_m": [float(cat.loc[cat.gmrt_imaged_summit, "gmrt_pure_height_med_m"].min()),
                                          float(cat.loc[cat.gmrt_imaged_summit, "gmrt_pure_height_med_m"].max())],
        "gmrt_height_p35_bg_range_m": [float(cat.loc[cat.gmrt_imaged_summit, "gmrt_pure_height_m"].min()),
                                       float(cat.loc[cat.gmrt_imaged_summit, "gmrt_pure_height_m"].max())],
        "n_gmrt_imaged": int(cat.gmrt_imaged_summit.sum()),
        "n_gmrt_zero": int((cat.gmrt_mask_cov_core <= 0).sum()),
        "near_gmrt_edge": sorted(int(x) for x in cat.loc[cat.near_gmrt_edge, "v1_rank"]),
        "gmrt_threshold_marginal": sorted(int(x) for x in cat.loc[cat.gmrt_threshold_marginal, "v1_rank"]),
        "knoll_localization_sensitive": sorted(int(x) for x in cat.loc[cat.knoll_localization_sensitive.astype(bool), "v1_rank"]),
        "class_a_near_y20_base": sorted(int(x) for x in cat.loc[(cat.novelty_class == "A_NO_CATALOG_ENTRY_25KM")
                                                                 & (cat.cat_dist_y20_base_km < CATALOG_CLEAR_KM), "v1_rank"]),
        "threshold_marginal": sorted(int(x) for x in cat.loc[cat.threshold_marginal, "v1_rank"]),
        "near_robust": sorted(int(x) for x in cat.loc[cat.near_robust, "v1_rank"]),
        "knoll_class_flips_2022": sorted(int(x) for x in cat.loc[cat.knoll_class_flips_2022, "v1_rank"]),
        "closure_needs_r40": sorted(int(x) for x in cat.loc[cat.closure_needs_r40, "v1_rank"]),
        "knoll_class_grid_sensitive": sorted(int(x) for x in cat.loc[cat.knoll_class_grid_sensitive, "v1_rank"]),
        "b_knoll_much_deeper": sorted(int(x) for x in cat.loc[cat.novelty_class.str.startswith("B_")
                                                              & (cat.summit_above_knoll_depth_m >= KNOLL_DEPTH_GAP_M), "v1_rank"]),
        "weak_summit_gravity": sorted(int(x) for x in cat.loc[~cat.summit_gravity_support, "v1_rank"]),
        "thresholds": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))},
        "closure": {"CLOSURE_RMAX_KM": CLOSURE_RMAX_KM, "GMRT_GAP_FILL_KM": GMRT_GAP_FILL_KM},
        "calderas_resolved": int(cat.has_caldera.astype(bool).sum()),
    }
    (ROOT_DIR / "results_v2.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["groups"], indent=1))
    print(cat[["v1_rank", "release_group", "evidence_tier", "novelty_class", "evidence_reasons"]].to_string(index=False))


if __name__ == "__main__":
    main()
