"""verify_release.py — independent recomputation of the release-v2 numbers.

Default (online) mode re-downloads the per-candidate cutouts into a fresh temporary directory (no cache reuse):
GEBCO 2026 elevation + TID cutouts (CEDA OPeNDAP), GEBCO 2022/2024 elevation + TID, GMRT GridServer topo-mask grids.
It does NOT re-download the global inputs fetched once by download_data.py: Scripps topo_27.1 / curv_34.1 / SID_V2.7
grids, the five seamount catalogs, the SCUFN gazetteer and the GMRT swath polygons; those are read from data_grids/ and
data_catalogs/. It then recomputes for all 25 candidates:
  * Stage-2 metrics (analyze_candidate): summit position/depth, heights, gravity at summit and within 8 km;
  * GMRT coverage, nearest sounding and median-background height; GEBCO 2022/2024 history and relocation fields;
  * all catalog distances from the raw catalog files;
  * the GEBCO 2022 summit difference (delta_2022_2026_m) from an independent GEBCO 2022 cutout;
  * closed-contour relief (all cells, TID = 11, GMRT soundings, gap-filled soundings), the summit-to-sounding-gap
    distance and the knoll-on-edifice test (closure_v2.compute, fresh GEBCO/GMRT downloads);
  * the knoll relocation class, a second time with delta_2022_2026_m taken from the independent GEBCO 2022 cutout;
  * the evidence tier / novelty class / release group (classify_v2.classify on the recomputed values);
and compares every value with catalog_v2.csv. Online mode also re-queries the provenance sources (IBCSO v2, EMODnet,
R2R) and the SCAR / New Zealand gazetteers and compares with provenance_v2.csv / gazetteer_v2.csv.

Not recomputed (too costly; consistency checks only): the controls and the Stage-1 search funnel. For those it checks that
the summary JSONs agree with their per-seed / per-peak tables. It also re-renders README.md / REPORT_DEEP_SEA.md and
requires byte equality, and runs hygiene checks.

  python verify_release.py            # online recomputation of the catalog (~15-25 min)
  python verify_release.py --offline  # same checks, reading the local caches instead of re-downloading. The caches
                                      # (data_cache/) are NOT shipped: --offline only works after an online run or
                                      # after running the pipeline scripts, which fill them.
"""

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True  # keep the release directory free of __pycache__
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import analyzer  # noqa: E402
import audit_candidates as atd  # noqa: E402
import verify_candidates as vd  # noqa: E402
from catalog_utils import CatalogMatcher  # noqa: E402
import classify_v2  # noqa: E402
import build_docs_v2  # noqa: E402
import closure_v2  # noqa: E402
import gazetteer_v2  # noqa: E402
import provenance_v2  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def close(a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all(both_nan | (np.abs(a - b) <= tol)))


def maxdiff(a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    return float(np.nanmax(d)) if np.any(np.isfinite(d)) else 0.0


def main():
    offline = "--offline" in sys.argv
    cat = pd.read_csv(ROOT_DIR / "catalog_v2.csv").sort_values("v1_rank").reset_index(drop=True)
    if not offline:
        tmp = Path(tempfile.mkdtemp(prefix="dss_verify_"))
        for sub in ("cut", "gmrt", "mask", "hist"):
            (tmp / sub).mkdir()
        analyzer.CACHE_DIR = str(tmp / "cut")
        vd.GMRT_CACHE_DIR = str(tmp / "gmrt")
        vd.GMRT_MASK_DIR = str(tmp / "mask")
        atd.HIST_CACHE_DIR = tmp / "hist"
        closure_v2.CACHE = tmp / "closure"
        provenance_v2.CACHE = tmp / "provenance"
        gazetteer_v2.CACHE = tmp / "gazetteer"
        print("Online mode: every GEBCO/GMRT input is re-downloaded into a fresh temporary directory")
    ds = analyzer.OceanDatasets(use_opendap=not offline)
    cm = CatalogMatcher()
    swaths = vd.load_gmrt_swath_index()

    rec = []
    for _, r in cat.iterrows():
        cut = ds.fetch_cutout(float(r.peak_lon), float(r.peak_lat), half_km=65.0)
        res = analyzer.analyze_candidate(cut, peak_search_km=6.0)
        row = dict(r)
        for k in ("peak_lon", "peak_lat", "peak_elev_m", "base_depth_m", "height_m", "height_mb_only_m", "snr",
                  "vgg_peak_E", "vgg_snr", "vgg_offset_km", "vgg_summit_E", "vgg_summit_snr", "peak_tid",
                  "tid11_mb_core5_frac", "tid11_ann_frac", "tid11_mb_frac", "mb_az_bins_12", "ray11_base_16",
                  "r_base_km", "has_caldera"):
            row[k] = res.get(k, np.nan)
        row["pass_all_recomputed"] = bool(res.get("pass_all", False))
        catd = cm.inspect_point(float(res["peak_lon"]), float(res["peak_lat"]))
        for k, v in catd.items():
            if isinstance(v, (int, float, np.floating, np.integer, bool, np.bool_)):
                row[f"cat_{k}"] = v
        row.update(atd.audit_one(pd.Series(row), ds, swaths, cm))
        rec.append(row)
        print(f"  recomputed #{int(r.v1_rank)}", flush=True)
    rc = pd.DataFrame(rec)

    check("all 25 still pass Stage 2", bool(rc.pass_all_recomputed.all()))
    for c in ("peak_lon", "peak_lat", "peak_elev_m", "base_depth_m", "height_m", "height_mb_only_m", "peak_tid",
              "summit_tid_2022", "summit_tid_2024", "summit_tid_2026"):
        check(f"{c} identical", close(rc[c], cat[c], 1e-6), f"max |Δ| = {maxdiff(rc[c], cat[c]):.3g}")
    tols = {"vgg_peak_E": 1e-4, "vgg_summit_E": 1e-4, "vgg_summit_snr": 1e-4, "vgg_offset_km": 1e-6,
            "tid11_mb_core5_frac": 1e-9, "gmrt_mask_cov_core": 1e-9, "gmrt_nearest_valid_km": 1e-6,
            "gmrt_pure_height_m": 1e-3, "gmrt_pure_height_med_m": 1e-3, "delta_2022_2026_r25_m": 1e-6,
            "peak22_r15_offset_km": 1e-6, "cat_dist_gev_km": 1e-6, "cat_dist_kw_km": 1e-6, "cat_dist_scufn_km": 1e-6,
            "cat_dist_y20_km": 1e-6, "cat_dist_y20_base_km": 1e-6, "cat_dist_y11_smt_km": 1e-6,
            "cat_dist_y11_knoll_km": 1e-6, "cat_dist_y11_tall_knoll_km": 1e-6, "cat_y11_knoll_height_m": 1e-9,
            "cat_gev_min_15r_margin_km": 1e-6}
    for c, tol in tols.items():
        check(f"{c} reproduced (tol {tol})", close(rc[c], cat[c], tol), f"max |Δ| = {maxdiff(rc[c], cat[c]):.3g}")
    clo = closure_v2.compute(offline, aud=rc[["v1_rank", "peak_lon", "peak_lat"]]).sort_values("v1_rank").reset_index(drop=True)
    d22 = rc.peak_elev_m.values - clo.z2022_max_r6_m.values
    check("delta_2022_2026_m recomputed from an independent GEBCO 2022 cutout", close(d22, cat.delta_2022_2026_m, 0.5),
          f"max |Δ| = {maxdiff(d22, cat.delta_2022_2026_m):.3g}")
    for c in ("closed_relief_all_m", "closed_relief_all_r40_m", "closed_relief_tid11_m", "closed_relief_gmrt_m",
              "closed_relief_gmrt_fill0_m", "closed_relief_gmrt_fill025_m", "closed_relief_gmrt_fill05_m", "closed_relief_gmrt_fill_m",
              "closed_relief_2022_m", "mb_closed_relief_m", "gmrt_summit_to_gap_km", "knoll_dist_km", "knoll_elev_m",
              "knoll_max_to_summit_km_2026", "knoll_max_to_summit_km_2022",
              "knoll_relief_above_saddle_2026_m", "knoll_relief_above_saddle_2022_m",
              "n_knolls_25km", "knoll_min_relief_2026_m", "knoll_min_relief_2022_m",
              "knoll_min_relief_2026_nearestcell_m", "knoll_min_relief_2022_nearestcell_m"):
        check(f"{c} recomputed", close(clo[c], cat[c], 1e-6), f"max |Δ| = {maxdiff(clo[c], cat[c]):.3g}")
        rc[c] = clo[c].values
    for c in ("knoll_on_edifice", "knoll_on_edifice_2022", "knoll_on_edifice_any", "knoll_localization_sensitive",
              "knoll_any_near_threshold", "knolls_25km",
              "closed_how_gmrt_fill0", "closed_how_gmrt_fill025", "closed_how_gmrt_fill05"):
        txt = lambda v: [str(x) for x in v.fillna("")]  # an empty string round-trips through CSV as NaN
        check(f"{c} recomputed", txt(clo[c]) == txt(cat[c]))
        rc[c] = clo[c].values
    check("relocation class reproduced", bool((rc.knoll_reloc_class.astype(str).values == cat.knoll_reloc_class.astype(str).values).all()))
    reloc_indep = []
    for i, r in rc.iterrows():
        row = r.copy()
        row["delta_2022_2026_m"] = d22[i]  # not the shipped value: avoids a circular check
        reloc_indep.append(str(atd.audit_one(row, ds, swaths, cm)["knoll_reloc_class"]))
    check("relocation class reproduced with delta from the independent GEBCO 2022 cutout",
          reloc_indep == [str(x) for x in cat.knoll_reloc_class])

    rcl = classify_v2.classify(rc).sort_values("v1_rank").reset_index(drop=True)
    for c in ("evidence_tier", "novelty_class", "release_group"):
        check(f"{c} reproduced from recomputed values", bool((rcl[c].values == cat[c].values).all()))
    res = json.loads((ROOT_DIR / "results_v2.json").read_text())
    deeper = rcl.novelty_class.str.startswith("B_") & (rcl.summit_above_knoll_depth_m >= classify_v2.KNOLL_DEPTH_GAP_M)
    for k in ("near_gmrt_edge", "threshold_marginal", "gmrt_threshold_marginal", "near_robust", "knoll_class_grid_sensitive", "knoll_class_flips_2022",
              "closure_needs_r40", "knoll_localization_sensitive", "class_a_near_y20_base", "b_knoll_much_deeper"):
        if k == "b_knoll_much_deeper":
            sel = deeper
        elif k == "class_a_near_y20_base":
            sel = (rcl.novelty_class == "A_NO_CATALOG_ENTRY_25KM") & (rcl.cat_dist_y20_base_km < classify_v2.CATALOG_CLEAR_KM)
        else:
            sel = rcl[k].astype(bool)
        check(f"flag {k} reproduced", sorted(int(x) for x in rcl.loc[sel, "v1_rank"]) == res[k])
    for g, members in res["groups"].items():
        check(f"group {g} membership", sorted(int(x) for x in rcl.loc[rcl.release_group == g, "v1_rank"]) == members)

    c2 = json.loads((ROOT_DIR / "controls_v2_summary.json").read_text())
    e2e = pd.read_csv(ROOT_DIR / "controls_e2e_recall.csv")
    h = e2e[e2e.group.isin(["rand20", "new30"])]
    check("e2e held-out n", len(h) == c2["e2e"]["heldout50"]["n"])
    check("e2e held-out Stage-1 seeded", int((h.s1_stratum != "NONE").sum()) == c2["e2e"]["heldout50"]["s1_seeded"])
    check("e2e held-out pass", int(h.e2e_pass.sum()) == c2["e2e"]["heldout50"]["e2e_pass"])
    check("e2e pool Stage-1 seeded", int((e2e.s1_stratum != "NONE").sum()) == c2["e2e"]["all_pool"]["s1_seeded"])
    oos = pd.read_csv(ROOT_DIR / "controls_corridor_oos.csv")
    ev = oos[oos.status == "EVALUATED"]
    check("corridor OOS evaluated", len(ev) == c2["corridor_oos"]["n_evaluated"])
    check("corridor OOS passes", int(((ev.pass_all == True) & (ev.ch1_catalog_ok == True)).sum()) == c2["corridor_oos"]["n_pass_and_catalog_clear"])
    st = pd.read_csv(ROOT_DIR / "controls_structural_heldout.csv")
    ev = st[st.status == "EVALUATED"]
    check("structural evaluated", len(ev) == c2["structural_heldout"]["n_evaluated"])
    check("structural passes", int((ev.pass_all == True).sum()) == c2["structural_heldout"]["n_stage2_pass"])

    s1 = json.loads((ROOT_DIR / "stage1_summary.json").read_text())
    check("stage1_global_candidates rows = ch1_morph_survivors", len(pd.read_csv(ROOT_DIR / "stage1_global_candidates.csv")) == s1["ch1_morph_survivors"])
    check("stage1_gmrt_intersect rows = ch1_gmrt_intersect", len(pd.read_csv(ROOT_DIR / "stage1_gmrt_intersect.csv")) == s1["ch1_gmrt_intersect"])
    check("stage1_recent_mb rows = ch2_catalog_prefiltered_peaks", len(pd.read_csv(ROOT_DIR / "stage1_recent_mb_candidates.csv")) == s1["ch2_catalog_prefiltered_peaks"])
    n_surv = len(pd.read_csv(ROOT_DIR / "candidates_verified_stratified.csv")) + len(pd.read_csv(ROOT_DIR / "candidates_verified_recent_mb.csv"))
    check("survivors = ch1 + ch2", n_surv == s1["ch1_survivors"] + s1["ch2_survivors"])
    check("no failed seeds/tiles", s1["ch1_seeds_failed"] == 0 and s1["ch2_seeds_failed"] == 0 and s1["ch2_tiles_failed"] == 0)

    if not offline:
        pv = provenance_v2.compute(False)
        ship = pd.read_csv(ROOT_DIR / "provenance_v2.csv")
        check("provenance_v2.csv re-queried identically",
              pv[["v1_rank", "source", "id"]].astype(str).values.tolist() == ship[["v1_rank", "source", "id"]].astype(str).values.tolist()
              and close(pv.dist_km, ship.dist_km, 0.05))
        gz = gazetteer_v2.compute(False)
        shipg = pd.read_csv(ROOT_DIR / "gazetteer_v2.csv")
        cols = [c for c in shipg.columns if "within" in c or c.endswith("nearest")]
        check("gazetteer_v2.csv re-queried identically", gz[cols].astype(str).values.tolist() == shipg[cols].astype(str).values.tolist())

    d = build_docs_v2.load()
    check("README.md regenerated identically", build_docs_v2.build_readme(d) == (ROOT_DIR / "README.md").read_text())
    check("REPORT_DEEP_SEA.md regenerated identically", build_docs_v2.build_report(d) == (ROOT_DIR / "REPORT_DEEP_SEA.md").read_text())

    bad = []
    pat = re.compile(r"(/Users/|/Volumes/|/home/[a-z]|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[a-z]{2,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})")
    for p in ROOT_DIR.iterdir():
        if p.is_file() and p.suffix in (".py", ".md", ".csv", ".json", ".txt") and p.name != "verify_release.py":
            m = pat.search(p.read_text(errors="ignore"))
            if m:
                bad.append(f"{p.name}:{m.group(0)}")
    check("no absolute paths, emails or tokens in shipped text files", not bad, "; ".join(bad[:5]))
    check("no __pycache__ in release directory", not (ROOT_DIR / "__pycache__").exists() or "--allow-pycache" in sys.argv)

    print(f"\n{'ALL CHECKS PASSED' if not FAILS else str(len(FAILS)) + ' CHECK(S) FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
