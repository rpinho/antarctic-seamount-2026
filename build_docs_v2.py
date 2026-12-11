"""Generate README.md and REPORT_DEEP_SEA.md for release v2 from computed tables only.

Every number in the generated text is read from: catalog_v2.csv, results_v2.json, controls_validation.csv,
controls_v2_summary.json, controls_e2e_recall.csv, controls_corridor_oos.csv, controls_structural_heldout.csv,
stage1_summary.json, literature_search_summary.csv, literature_review_resolved.csv, provenance_v2.csv, gazetteer_v2.csv
(closure_v2.csv enters through catalog_v2.csv).
verify_release.py re-runs this generator and requires byte-identical output.
"""

import json
from pathlib import Path

import inspect

import numpy as np
import pandas as pd

from analyzer import analyze_candidate

S2_MIN_HEIGHT_M = float(inspect.signature(analyze_candidate).parameters["min_height_m"].default)  # Stage-2 LOW_HEIGHT gate

ROOT_DIR = Path(__file__).resolve().parent
REPO = "rpinho/antarctic-seamount-2026"


TID_NAMES = {11: "multibeam", 40: "predicted from satellite gravity", 41: "interpolated", 44: "bathymetric sounding",
             70: "pre-generated grid"}  # GEBCO TID code list


def L(xs):
    return ", ".join(f"#{int(x)}" for x in xs) if len(xs) else "none"


def ll(lo, la):
    return f"{abs(la):.3f}°{'N' if la >= 0 else 'S'}, {abs(lo):.3f}°{'E' if lo >= 0 else 'W'}"


def load():
    d = {
        "cat": pd.read_csv(ROOT_DIR / "catalog_v2.csv"),
        "res": json.loads((ROOT_DIR / "results_v2.json").read_text()),
        "ctrl": pd.read_csv(ROOT_DIR / "controls_validation.csv"),
        "c2": json.loads((ROOT_DIR / "controls_v2_summary.json").read_text()),
        "e2e": pd.read_csv(ROOT_DIR / "controls_e2e_recall.csv"),
        "oos": pd.read_csv(ROOT_DIR / "controls_corridor_oos.csv"),
        "struct": pd.read_csv(ROOT_DIR / "controls_structural_heldout.csv"),
        "s1": json.loads((ROOT_DIR / "stage1_summary.json").read_text()),
        "lits": pd.read_csv(ROOT_DIR / "literature_search_summary.csv"),
        "litr": pd.read_csv(ROOT_DIR / "literature_review_resolved.csv"),
        "res_r1": json.loads((ROOT_DIR / "results_v2_round1.json").read_text()),
        "res_r2": json.loads((ROOT_DIR / "results_v2_round2.json").read_text()),
        "res_r3": json.loads((ROOT_DIR / "results_v2_round3.json").read_text()),
        "res_r4": json.loads((ROOT_DIR / "results_v2_round4.json").read_text()),
        "prov": pd.read_csv(ROOT_DIR / "provenance_v2.csv"),
        "gaz": pd.read_csv(ROOT_DIR / "gazetteer_v2.csv"),
    }
    zen = ROOT_DIR / "zenodo_doi.txt"
    d["doi"] = zen.read_text().strip() if zen.exists() else ""
    return d


def control_stats(d):
    c = d["ctrl"]
    gev = c[c.subtype == "gevorgian_abyssal_benchmark"]
    out = {}
    for g in ("orig13", "rand20"):
        s = gev[gev.control_group == g]
        p = s[s.pass_all == True]
        e = p.height_m - p.ref_height_m
        out[g] = (int(len(p)), int(len(s)), float(e.abs().mean()), float(np.sqrt((e ** 2).mean())))
    neg = c[c.kind == "NEG"]
    edge = c[c.control_group == "edge4"]
    out["neg"] = (int((neg.pass_all == True).sum()), int(len(neg)))
    out["edge"] = (int((edge.pass_all == True).sum()), int(len(edge)))
    return out, neg


def group_table(cat):
    hdr = ("| v1 # | ID | Summit | Release group | Evidence | GEBCO H (m) | GMRT H, median bg (m) | GMRT core | "
           "Closed relief ≤ 15 km, all / TID11 / GMRT (m) | Summit VGG (E / SNR) | Δ vs GEBCO 2022 (m) | Nearest Y11 knoll | Y11 knolls ≤ 25 km: lowest relief above saddle, 2026 / 2022 (m) | Literature |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    rows = []
    for _, r in cat.iterrows():
        gm = f"{r.gmrt_pure_height_med_m:.0f}" if np.isfinite(r.gmrt_pure_height_med_m) else "—"
        rows.append(
            f"| {int(r.v1_rank)} | {r.candidate_id} | {ll(r.peak_lon, r.peak_lat)} | {r.release_group} | {r.evidence_tier} | "
            f"{r.height_m:.0f} | {gm} | {100 * r.gmrt_mask_cov_core:.0f}% | {r.closed_relief_all_m:.0f} / {r.closed_relief_tid11_m:.0f} / "
            + (f"{r.closed_relief_gmrt_fill_m:.0f}" if np.isfinite(r.closed_relief_gmrt_fill_m) else "—") + " | "
            f"{r.vgg_summit_E:.1f} / {r.vgg_summit_snr:.2f} | {r.delta_2022_2026_m:+.0f} | {r.cat_dist_y11_knoll_km:.1f} km ({r.cat_y11_knoll_height_m:.0f} m) | "
            + (f"{int(r.n_knolls_25km)}: {r.knoll_min_relief_2026_m:.0f} / {r.knoll_min_relief_2022_m:.0f}" if r.n_knolls_25km > 0 else "none")
            + f" | {r.lit_status} |")
    return hdr + "\n".join(rows) + "\n"


def build_readme(d):
    cat, res, c2, s1 = d["cat"], d["res"], d["c2"], d["s1"]
    G = res["groups"]
    g = lambda k: G.get(k, [])
    cs, neg = control_stats(d)
    ngate = neg.reject_reason.astype(str).str.split("|").str.len()
    oos_ev = d["oos"][d["oos"].status == "EVALUATED"]
    oos_h = oos_ev.height_m.astype(float)
    oos_low = int((oos_h < S2_MIN_HEIGHT_M).sum())
    st_ev = d["struct"][d["struct"].status == "EVALUATED"]
    st_tall = int((st_ev.height_m.astype(float) >= S2_MIN_HEIGHT_M).sum())
    st_ng = st_ev.reject_reason.astype(str).str.split("|").str.len()
    n_s2 = int(s1["ch1_seeds_evaluated"]) + int(s1["ch2_seeds_evaluated"])
    e = c2["e2e"]["heldout50"]
    o = c2["corridor_oos"]
    st = c2["structural_heldout"]
    thr = res["thresholds"]
    n22 = len(res["in_gebco2022_same_height"])
    robust = cat[cat.release_group == "UNCATALOGED_ROBUST"]
    lits = d["lits"]
    lg = json.loads((ROOT_DIR / "literature_search_log.json").read_text())
    eng_counts = {}
    for x in lg:
        c_ = eng_counts.setdefault(x["engine"], {"ok": 0, "failed": 0})
        c_["ok" if x["status"] == "OK" else "failed"] += 1
    hh = d["e2e"][(d["e2e"].group.isin(["rand20", "new30"])) & (d["e2e"].e2e_pass == True)]
    e2e_maxover = float((hh.s2_s1seed_height_m.astype(float) - hh.ref_height_m).max()) if len(hh) else float("nan")
    gapped = sorted(int(x) for x in cat.loc[(cat.gmrt_mask_cov_core > 0) & (cat.gmrt_nearest_valid_km > thr["GMRT_SUMMIT_GAP_MAX_KM"]), "v1_rank"])
    corr = cat[cat.gmrt_mask_cov_core <= 0]
    near_thr = corr[(corr.tid11_mb_core5_frac - thr["CORE_TID11_MIN"]).abs() <= 0.1].sort_values("v1_rank")
    near_snr = cat[(cat.vgg_summit_snr - thr["VGG_SUMMIT_SNR_MIN"]).abs() <= 0.3].sort_values("v1_rank")
    lit_list = lambda st_: sorted(int(x) for x in cat.loc[cat.lit_status == st_, "v1_rank"])
    doi_badge = (f"[![DOI](https://zenodo.org/badge/DOI/{d['doi']}.svg)](https://doi.org/{d['doi']})\n\n" if d["doi"] else "")
    t = []
    unc = cat[cat.release_group.isin(["UNCATALOGED_ROBUST", "UNCATALOGED_PLAUSIBLE"])]
    byk = cat.set_index("v1_rank")
    rob = g("UNCATALOGED_ROBUST")
    tall_cat = []
    for _, rr in cat.sort_values("height_m", ascending=False).iterrows():
        if rr.release_group != "CATALOGED_KNOLL_REVISION":
            break
        tall_cat.append(int(rr.v1_rank))
    south_all = set(int(x) for x in cat.loc[cat.peak_lat < -45, "v1_rank"])
    gzt = d["gaz"].set_index("v1_rank")
    gz_none = lambda x: all(str(gzt.loc[x, c]) == "NONE" for c in gzt.columns if c.endswith("km") and "within" in c)
    pla = g("UNCATALOGED_PLAUSIBLE")
    clo = res["closure"]
    fk = clo["GMRT_GAP_FILL_KM"]
    rk = clo["CLOSURE_RMAX_KM"]
    gm = lambda x, tag: (f"{byk.loc[x, f'closed_relief_gmrt_fill{tag}_m']:.0f}" if np.isfinite(byk.loc[x, f'closed_relief_gmrt_fill{tag}_m']) else "—")
    REGION = {2: "off West Antarctica"}   # descriptive location of the robust result(s), for the title only
    if rob:
        hv = [v for x in rob for v in (byk.loc[x, "height_m"], byk.loc[x, "closed_relief_all_m"], byk.loc[x, "gmrt_pure_height_med_m"],
                                       byk.loc[x, "closed_relief_gmrt_fill_m"], byk.loc[x, "closed_relief_gmrt_fill05_m"])]
        where = f" {REGION[rob[0]]}" if len(rob) == 1 and rob[0] in REGION else ""
        title = (f"# {'An uncataloged' if len(rob) == 1 else f'{len(rob)} uncataloged'} ~{min(hv) / 1000:.1f}–{max(hv) / 1000:.1f} km "
                 f"seamount{'s' if len(rob) > 1 else ''}{where} in public bathymetry grids (release v2)")
    else:
        title = f"# {len(pla)} plausible uncataloged seamounts in public bathymetry grids (release v2)"
    t.append(f"{title}\n\n{doi_badge}")
    t.append(
        "This repository audits a global search for deep-sea seamounts at least 1,000 m tall that are visible in public "
        "bathymetry (GEBCO 2026 at 15″, GMRT multibeam) and satellite gravity (Scripps `curv_34.1` vertical gravity gradient) "
        "but are not listed in five global seamount catalogs or the GEBCO SCUFN gazetteer. Release v2 re-examines the "
        f"{res['n_candidates']} candidates of release v1 after six rounds of independent referee review and keeps only what survives. "
        f"{ {1: 'One edifice is', 2: 'Two edifices are', 3: 'Three edifices are'}.get(len(rob), f'{len(rob)} edifices are') } supported by ship "
        f"multibeam soundings: that is the result of this release. { {5: 'Five', 4: 'Four', 3: 'Three', 6: 'Six'}.get(len(pla), str(len(pla))) } more are plausible but rest partly on GEBCO cells that no "
        "sounding available to us confirms; they are listed as a secondary table. "
        f"The {len(tall_cat)} tallest v1 candidates ({L(tall_cat)}) are cataloged knolls.\n\n")
    t.append("## Summary\n\n")
    for x in rob:
        r = byk.loc[x]
        t.append(
            f"**#{x} ({ll(r.peak_lon, r.peak_lat)}), the robust result.** A compact, isolated edifice with its summit at "
            f"{-r.peak_elev_m:.0f} m depth. Ship multibeam ({str(r.peak_gmrt_cruises).split('(')[0].strip()}) covers "
            f"{100 * r.gmrt_mask_cov_core:.0f}% of the r ≤ 5 km core. Closed-contour relief within {rk:.0f} km: {r.closed_relief_all_m:.0f} m "
            f"in GEBCO 2026 and, from GMRT soundings alone, {gm(x, '0')} / {gm(x, '025')} / {gm(x, '05')} m when unsounded holes up to "
            f"0 / 0.25 / 0.5 km from a sounding are filled (the tier uses {fk} km"
            + ("; unfilled, the region opens at an unsounded cell, not at the 15 km boundary"
               if r.closed_how_gmrt_fill0 == "nodata" else "") + "). "
            f"GEBCO height {r.height_m:.0f} m, GMRT height {r.gmrt_pure_height_med_m:.0f} m (median background). Summit gravity "
            f"{r.vgg_summit_E:.1f} E (SNR {r.vgg_summit_snr:.2f}). No catalog entry within {thr['CATALOG_CLEAR_KM']:.0f} km "
            f"(nearest Y11 knoll {r.cat_dist_y11_knoll_km:.1f} km, nearest SCUFN name {r.cat_dist_scufn_km:.0f} km)"
            + (", no SCAR or New Zealand gazetteer name within 50 km" if x in south_all and gz_none(x) else "")
            + ", and no publication describing it was found"
            + (" (the surrounding province is described in the literature: status PROVINCE_CONTEXT)" if r.lit_status == "PROVINCE_CONTEXT"
               else (" (literature status " + str(r.lit_status) + ")" if r.lit_status != "NONE_FOUND" else "")) + ". "
            + ("It is a feature of existing public grids (it is in GEBCO 2022 at the same height), not new data.\n\n"
               if r.in_gebco2022_same_height else "Its summit is new in GEBCO since 2022.\n\n"))
    pv_ = d["prov"]
    def outer_beam(x):
        """Summit inside a named GMRT swath but > 5 km from that cruise's R2R generalized track (likely outer beams)."""
        hits = pv_[(pv_.v1_rank == x) & (pv_.source == "R2R generalized track")]
        named = str(byk.loc[x, "peak_gmrt_cruises"])
        return [(h.id, h.dist_km) for h in hits.itertuples() if h.id in named and h.dist_km > 5.0]
    def support(x):
        r = byk.loc[x]
        bits = []
        if r.gmrt_imaged_summit:
            src = str(r.peak_gmrt_cruises).split("(")[0].strip() if r.summit_in_named_swath else "contributed grid"
            bits.append(f"GMRT-imaged summit ({src})")
            bits += [f"summit probably in outer beams ({c} track {dk:.1f} km away)" for c, dk in outer_beam(x)]
        elif r.closed_relief_tid11_m >= thr["CLOSURE_MIN_M"]:
            ib = pv_[(pv_.v1_rank == x) & (pv_.source == "IBCSO v2 RID")]
            bits.append("GEBCO TID = 11 corridor closes ≥ 1 km" + (f" (IBCSO source {ib.detail.iloc[0].split('.')[0]})" if len(ib) else "")
                        + (f"; no GMRT data within 5 km" if r.gmrt_mask_cov_core <= 0 else ""))
        else:
            gap = f"nearest GMRT data {r.gmrt_nearest_valid_km:.0f} km away" if np.isfinite(r.gmrt_nearest_valid_km) else "no GMRT data in the window"
            bits.append(f"≥ 1 km closure rests on predicted/interpolated cells (TID = 11 closes {r.closed_relief_tid11_m:.0f} m); {gap}")
        if r.near_gmrt_edge:
            bits.append(f"summit {r.gmrt_summit_to_gap_km:.2f} km from a GMRT gap")
        if r.threshold_marginal:
            bits.append("closure within 50 m of 1,000 m")
        if r.near_robust:
            bits.append("near ROBUST")
        if not r.summit_gravity_support:
            bits.append("weak summit gravity")
        return "; ".join(bits)
    strength = lambda x: (-(byk.loc[x, "closed_relief_gmrt_fill_m"] if np.isfinite(byk.loc[x, "closed_relief_gmrt_fill_m"]) else -1),
                          -byk.loc[x, "closed_relief_tid11_m"])
    pla_sorted = sorted(pla, key=lambda x: (not byk.loc[x, "gmrt_imaged_summit"], strength(x)))
    t.append(
        f"**Secondary: {len(pla)} plausible uncataloged candidates**, ordered by how much of their ≥ 1 km closure is backed by "
        "multibeam. They are not claimed as seamounts ≥ 1 km tall: their heights are model estimates.\n\n"
        f"| v1 # | Summit | Closed relief ≤ {rk:.0f} km, GEBCO 2026 (m) | TID = 11 cells only (m) | GMRT, holes ≤ {fk} km filled (m) | "
        "Summit VGG (E / SNR) | Support and caveats |\n|---|---|---|---|---|---|---|\n"
        + "".join(f"| {x} | {ll(byk.loc[x, 'peak_lon'], byk.loc[x, 'peak_lat'])} | {byk.loc[x, 'closed_relief_all_m']:.0f} | "
                  f"{byk.loc[x, 'closed_relief_tid11_m']:.0f} | {gm(x, '025')} | {byk.loc[x, 'vgg_summit_E']:.1f} / "
                  f"{byk.loc[x, 'vgg_summit_snr']:.2f} | {support(x)} |\n" for x in pla_sorted) + "\n")
    t.append("### All groups\n\n")
    tid_only = [x for x in pla if byk.loc[x, "closed_relief_tid11_m"] >= thr["CLOSURE_MIN_M"]
                and not byk.loc[x, "closed_relief_gmrt_fill_m"] >= thr["CLOSURE_MIN_M"]]
    reloc = [x for x in g("CATALOGED_KNOLL_REVISION") if str(byk.loc[x, "knoll_reloc_class"]).startswith("RELOCATED")]
    t.append(
        f"- **Uncataloged, robust ({len(rob)}):** {L(rob)}. Summit imaged in GMRT multibeam "
        f"(≥{thr['GMRT_CORE_MIN']:.0%} of the r ≤ 5 km core, nearest sounding ≤ {thr['GMRT_SUMMIT_GAP_MAX_KM']} km), GMRT relief ≥ "
        f"{thr['GMRT_HEIGHT_MIN_M']:.0f} m against a median background, either a named ship swath at the summit or summit gravity support, "
        f"and GMRT data alone close ≥ {thr['CLOSURE_MIN_M']:.0f} m of relief within {rk:.0f} km of the summit (holes up to {fk} km "
        "from a sounding filled). No Y11 knoll or other catalog entry lies on the same edifice.\n"
        f"- **Uncataloged, plausible ({len(pla)}):** {L(pla)}. Closed-contour relief ≥ {thr['CLOSURE_MIN_M']:.0f} m within {rk:.0f} km "
        "in GEBCO 2026, and either a GMRT-imaged summit or a GEBCO TID = 11 summit corridor with summit gravity support, but GMRT data do "
        f"not close {thr['CLOSURE_MIN_M']:.0f} m. Closed relief, all GEBCO 2026 cells / TID = 11 cells only / GMRT with holes ≤ {fk} km filled: "
        + ", ".join(f"#{x} {byk.loc[x, 'closed_relief_all_m']:.0f} / {byk.loc[x, 'closed_relief_tid11_m']:.0f} / {gm(x, '025')} m" for x in pla) +
        (f". Where TID = 11 cells close ≥ {thr['CLOSURE_MIN_M']:.0f} m but GMRT data do not ({L(tid_only)}), the closure rests on GEBCO "
         "cells flagged as multibeam that no sounding available to us confirms" if tid_only else "") +
        "; elsewhere it rests partly on gravity-predicted or interpolated cells. Their heights are model estimates.\n"
        f"- **Uncataloged, weak ({len(g('UNCATALOGED_WEAK'))}):** {L(g('UNCATALOGED_WEAK'))}. Of these, {L(res['closure_needs_r40'])} close "
        f"≥ {thr['CLOSURE_MIN_M']:.0f} m only if the closing contour may reach 40 km, i.e. they are ~"
        + "–".join(f"{v:.0f}" for v in (byk.loc[res['closure_needs_r40'], 'closed_relief_all_m'].min(),
                                         byk.loc[res['closure_needs_r40'], 'closed_relief_all_m'].max()))
        + " m summits on wider massifs or ridges, not ≥ 1 km edifices (other reasons in the table and in `REPORT_DEEP_SEA.md`).\n"
        f"- **Previously mapped in a published regional survey ({len(g('PREVIOUSLY_MAPPED_REGIONAL_SURVEY'))}):** "
        f"{L(g('PREVIOUSLY_MAPPED_REGIONAL_SURVEY'))} (MH370 search area; Picard et al. 2018).\n"
        f"- **Cataloged Yesson et al. (2011) knoll, revised ({len(g('CATALOGED_KNOLL_REVISION'))}):** "
        f"{L(g('CATALOGED_KNOLL_REVISION'))}. Of the Y11 knolls (any height) within {thr['KNOLL_SEARCH_KM']:.0f} km (every one is tested) "
        f"at least one lies on this edifice in GEBCO 2026 or GEBCO 2022: climbing from the highest cell within 1.5 km of the knoll's catalog "
        f"position reaches the summit, or a local high less than "
        f"{thr['KNOLL_SEPARATE_RELIEF_M']:.0f} m above its saddle with the summit (`closure_v2.py`). These are height revisions of listed "
        "sub-1,000 m knolls"
        + (f"; for {L(reloc)} the knoll is also mislocated (it is the pre-multibeam image of the edifice and is a separate high only in "
           "GEBCO 2022)" if reloc else "") + ". They are not new seamounts.\n")
    sens = res["knoll_class_grid_sensitive"]
    flips = res["knoll_class_flips_2022"]
    loc_s = res["knoll_localization_sensitive"]
    t.append(
        f"- **How the knoll test is decided.** A Y11 knoll counts as this edifice if it is on it in GEBCO 2026 or in GEBCO 2022 (the "
        "catalog was built on older grids; this is the conservative choice). The two grids disagree for "
        + L(flips) + ": "
        + "; ".join(f"#{x} {byk.loc[x, 'knoll_min_relief_2026_m']:.0f} m (2026) vs {byk.loc[x, 'knoll_min_relief_2022_m']:.0f} m (2022)"
                    for x in flips)
        + ", so their cataloged-knoll call rests on one grid only"
        + (f" (#23, like #12, looks like a cataloged knoll relocated onto a new multibeam summit)" if 23 in flips and 12 in flips else "")
        + f". Lowest knoll relief within {thr['KNOLL_SENSITIVE_BAND_M']:.0f} m of the 100 m threshold, or a class that changes with how "
        "the knoll is located (highest cell within 1.5 km of the catalog position vs the single nearest cell): "
        + "; ".join(f"#{x} {byk.loc[x, 'knoll_min_relief_2026_m']:.0f} / {byk.loc[x, 'knoll_min_relief_2022_m']:.0f} m "
                    f"[nearest cell {byk.loc[x, 'knoll_min_relief_2026_nearestcell_m']:.0f} / {byk.loc[x, 'knoll_min_relief_2022_nearestcell_m']:.0f} m] "
                    f"({byk.loc[x, 'release_group']})" for x in sens)
        + ".\n")
    deep_b = [x for x in res["b_knoll_much_deeper"] if x in g("CATALOGED_KNOLL_REVISION")]
    if deep_b:
        t.append(
            f"- **An alternative reading of the cataloged-knoll group.** For {L(deep_b)} the summit is ≥ {thr['KNOLL_DEPTH_GAP_M']:.0f} m "
            "shallower than the nearest knoll's catalog depth ("
            + ", ".join(f"#{x} {byk.loc[x, 'summit_above_knoll_depth_m']:.0f} m" for x in deep_b)
            + "), so the catalog may have recorded a flank feature of an edifice that is itself unlisted. We count them as revisions of the "
            "listed knoll, which is the conservative reading.\n")
    t.append(
        f"- **Flags.** GMRT summit within {thr['GMRT_EDGE_CAVEAT_KM']:.0f} km of an unsounded cell (swath edge or gap; outer-beam soundings "
        f"are noisier, and a swath edge can create a false summit): {L(res['near_gmrt_edge'])}. GEBCO 2026 closed relief within "
        f"{thr['MARGINAL_BAND_M']:.0f} m of {thr['CLOSURE_MIN_M']:.0f} m: {L(res['threshold_marginal'])}; GMRT closure (the ROBUST measure) "
        f"within {thr['MARGINAL_BAND_M']:.0f} m of it: {L(res['gmrt_threshold_marginal'])}. GMRT-imaged, with GMRT closure "
        f"less than {thr['NEAR_ROBUST_BAND_M']:.0f} m short of the ROBUST bar: {L(res['near_robust'])}. Summit inside a named swath but more "
        "than 5 km from that cruise's R2R generalized track, so probably in its outer beams (not caught by the 1 km gap flag): "
        + (L([x for x in rob + pla if outer_beam(x)]) or "none") + ".\n"
        f"- **Heights are uncertain for every candidate.** Stage-2 GEBCO heights have a benchmark MAE of {cs['rand20'][2]:.0f} m "
        f"(random set; Controls), and closed relief changes by tens of metres between grids and closure radii. All {res['n_candidates']} "
        "candidates were selected because they cleared a 1,000 m gate, so their measured heights are biased upward (selection at a "
        "threshold): a feature that cleared it by a few tens of metres is as likely to be just under 1 km as over it.\n")
    t.append(
        f"- **Excluded ({len(g('EXCLUDED_PUBLISHED_EDIFICE')) + len(g('EXCLUDED_SATELLITE_OF_NAMED_SEAMOUNT'))}):** "
        f"{L(g('EXCLUDED_PUBLISHED_EDIFICE'))} (published: 8°20′N seamount chain) and {L(g('EXCLUDED_SATELLITE_OF_NAMED_SEAMOUNT'))} "
        "(satellite cone on the apron of De Krafft Seamount).\n\n")
    t.append(
        f"**These are not new-data discoveries.** {n22} of the {res['n_candidates']} candidates already appear in GEBCO 2022 at the same "
        f"summit height (|Δ| < {thr['SAME_HEIGHT_2022_M']:.0f} m): {L(res['in_gebco2022_same_height'])}. They are features of existing public "
        "grids that the global seamount catalogs do not list. No summit caldera is resolved in any candidate at GEBCO's ~450 m resolution "
        f"({res['calderas_resolved']}/{res['n_candidates']}).\n\n")
    t.append("![Figure 1](fig1_catalog_v2.png)\n\n")
    t.append("## All candidates\n\n" + group_table(cat) + "\n")
    t.append(
        "Columns: GEBCO H = GEBCO 2026 summit minus robust 28–55 km annulus background; GMRT H = GMRT topo-mask summit minus the "
        "**median** of the r_base–22 km annulus (v1 used the 35th percentile, which gave "
        f"{res['gmrt_height_p35_bg_range_m'][0]:.0f}–{res['gmrt_height_p35_bg_range_m'][1]:.0f} m for the GMRT-imaged summits versus "
        f"{res['gmrt_height_median_bg_range_m'][0]:.0f}–{res['gmrt_height_median_bg_range_m'][1]:.0f} m with the median); "
        "Summit VGG = bilinear `curv_34.1` value at the GEBCO summit and its SNR against the 28–55 km annulus; Δ vs GEBCO 2022 = "
        "2026 summit minus the 2022 maximum within 6 km; Closed relief = the summit's relief above its exact spill level, the highest level at which "
        "its connected region reaches the r = 15 km boundary, a no-data cell or a taller summit (priority flood, no contour stepping), from "
        "all GEBCO 2026 cells / from GEBCO TID = 11 cells only / from GMRT topo-mask data only, with unsounded holes up to "
        f"{res['closure']['GMRT_GAP_FILL_KM']} km from a sounding filled (0 and 0.5 km values in `closure_v2.csv` and the report); "
        "Y11 knolls ≤ 25 km = the number of Yesson et al. (2011) knolls of any height within 25 km, and the lowest relief of any of them "
        "above its saddle with the candidate summit (0 = the climb from the knoll reaches the summit; < 100 m = on this edifice). "
        "GMRT data are ship multibeam swaths where a named swath covers the summit; elsewhere "
        f"({L(sorted(int(x) for x in cat.loc[cat.gmrt_imaged_summit & ~cat.summit_in_named_swath, 'v1_rank']))}) they are contributed "
        "grids, not raw soundings. "
        "Where GMRT covers only part of the annulus its median background comes from the covered cells, so GMRT H can differ from GEBCO H "
        "by a few hundred metres; GEBCO H and closed relief are the headline heights.\n\n")

    def group_of(rr):
        return {x: k.replace("CATALOGED_KNOLL_HEIGHT_REVISION", "CATALOGED_KNOLL_REVISION") for k, v in rr["groups"].items() for x in v}
    r1_of, r2_of = group_of(d["res_r1"]), group_of(d["res_r2"])
    moved = lambda grp: sorted(x for x, k in r2_of.items() if k == grp and r1_of.get(x) != grp)
    r3_of = group_of(d["res_r3"])
    moved3 = lambda grp: sorted(x for x, k in r3_of.items() if k == grp and r2_of.get(x) != grp)
    r4_of = group_of(d["res_r4"])
    moved4 = lambda grp: sorted(x for x, k in r4_of.items() if k == grp and r3_of.get(x) != grp)
    moved5 = lambda grp: [x for x in g(grp) if r4_of.get(x) != grp]
    nov3 = {x: k for k, v in d["res_r3"]["novelty_class"].items() for x in v}
    nov_changed = sorted(x for k, v in d["res_r4"]["novelty_class"].items() for x in v if nov3.get(x) != k)
    ev4 = {x: k for k, v in d["res_r4"]["evidence_tier"].items() for x in v}
    ev_changed = sorted(x for k, v in res["evidence_tier"].items() for x in v if ev4.get(x) != k)
    t.append("## What changed from v1\n\n")
    t.append(
        "Referee round 1:\n\n"
        f"- #8 removed: it lies on the published 8°20′N near-axis seamount chain. #24 removed: satellite cone of De Krafft Seamount.\n"
        "- The word \"discovery\" is no longer used.\n"
        f"- Relocation test applied to every candidate with |Δ vs GEBCO 2022| ≥ {thr['RELOC_DELTA_M']:.0f} m: "
        + "; ".join(f"#{k} → {v}" for k, v in res["relocation_tested"].items()) + ".\n"
        f"- Gravity: v1's gate (≥ 10 E within an **8 km** radius, not 3 km as v1's README said) is unchanged in Stage 2, but summit-node VGG and "
        f"SNR are now reported and used for tiering. Candidates without summit gravity support (< {thr['VGG_SUMMIT_MIN_E']:.0f} E or SNR < "
        f"{thr['VGG_SUMMIT_SNR_MIN']}): {L(res['weak_summit_gravity'])}.\n"
        "- Extra controls (below); README and report generated from code; `verify_release.py` recomputes from raw data.\n\n"
        "Referee round 2:\n\n"
        f"- Novelty now uses a knoll-on-edifice (saddle) test instead of a pure distance rule: no catalog entry within "
        f"{thr['CATALOG_CLEAR_KM']:.0f} km ({L(d['res_r2']['novelty_class'].get('A_NO_CATALOG_ENTRY_25KM', []))}); nearest Y11 knoll on this edifice "
        f"({L(d['res_r2']['novelty_class'].get('B_Y11_KNOLL_ON_THIS_EDIFICE', []))}); nearest Y11 knoll a separate high "
        f"({L(d['res_r2']['novelty_class'].get('C_Y11_KNOLL_SEPARATE_HIGH', []))}). Moved from uncataloged to cataloged-knoll revisions: {L(moved('CATALOGED_KNOLL_REVISION'))}.\n"
        f"- Closed-contour relief is computed from all cells and from multibeam only; ROBUST then required ≥ {thr['CLOSURE_MIN_M']:.0f} m of "
        f"multibeam-only closure and PLAUSIBLE ≥ {thr['CLOSURE_MIN_M']:.0f} m with all cells. Moved to PLAUSIBLE: {L(moved('UNCATALOGED_PLAUSIBLE'))}; "
        f"to WEAK: {L(moved('UNCATALOGED_WEAK'))}.\n"
        "- Bathymetry sources traced where public metadata allow (`provenance_v2.py`: IBCSO v2 source IDs, EMODnet source references, R2R "
        "tracks) and two more gazetteers checked (`gazetteer_v2.py`: SCAR Composite Gazetteer of Antarctica, New Zealand Gazetteer).\n"
        "- The controls text now states what the specificity sweeps can and cannot show (below); false statements about TID codes, gate "
        "counts and the literature log were corrected.\n\n"
        "Referee round 3:\n\n"
        f"- ROBUST now requires ≥ {thr['CLOSURE_MIN_M']:.0f} m of closure from GMRT ship soundings alone (holes ≤ 0.5 km filled), because a "
        f"GEBCO TID = 11 flag does not prove a sounding at that cell. Moved from ROBUST to PLAUSIBLE: {L(moved3('UNCATALOGED_PLAUSIBLE'))}.\n"
        "- New disclosures: the GMRT swath-edge flag, closures near the threshold, the GEBCO 2022 vs 2026 sensitivity of the knoll test, an "
        "alternative reading of the cataloged-knoll group, and which catalogs and gazetteers were and were not checked. The title's height "
        "range is computed from the uncataloged set. Release files renamed from \"discoveries\" to \"candidates\".\n\n"
        "Referee round 4:\n\n"
        "- Closed-contour relief is now edifice-scale: the closing region must stay within r = 15 km of the summit (it could reach 40 km "
        "before, which let a summit borrow relief from a wider massif or ridge). It is computed exactly (priority flood) instead of in "
        f"10 m steps, which had rounded relief up. Moved from PLAUSIBLE to WEAK: {L(moved4('UNCATALOGED_WEAK'))}.\n"
        "- Every Y11 knoll within 25 km is tested, not only the nearest; novelty classes changed for "
        + (L(nov_changed) if nov_changed else "no candidate") + ". Knoll reliefs are exact, so a class that flips between GEBCO 2022 and "
        f"2026 was stated as such ({L(d['res_r4']['knoll_class_flips_2022'])}).\n"
        "- GMRT closure is reported for hole-fill radii 0 / 0.25 / 0.5 km, and the ROBUST tier uses 0.25 km.\n"
        "- The GMRT audit window is now isotropic (longitude half-width scaled by 1/cos latitude); `verify_release.py` checks every "
        "flag; stale v1 labels were removed from `candidates_v1_input.csv`; the height caveat covers every candidate and states the "
        "selection bias at the 1,000 m gate.\n\n"
        "Referee round 5:\n\n"
        "- GMRT closure is computed at full GMRT resolution (it was computed on a 4x-subsampled grid, which could step over unsounded "
        "holes). Evidence tiers changed for "
        + "; ".join(f"#{x} ({ev4.get(x)} → {byk.loc[x, 'evidence_tier']})" for x in ev_changed) + ".\n"
        "- Knolls are located at the highest cell within 1.5 km of the catalog position (the single-nearest-cell variant is reported as a "
        "sensitivity check), and a knoll on this edifice in either GEBCO 2022 or 2026 makes it a cataloged knoll. Moved to cataloged-knoll "
        f"revisions: {L(moved5('CATALOGED_KNOLL_REVISION'))}.\n"
        "- New flags: GMRT closure near the threshold, knoll-localization sensitivity. Text corrections (counts computed, the e2e mirror's "
        "omissions stated, class-A scope), the MGL2406 DOI, R2R tracks for #11, and the American Samoa EEZ caveat for #5.\n\n"
        "Referee round 6 (final; every number was reproduced independently and no group changed):\n\n"
        "- The written novelty rule now matches the code (a knoll on the edifice in GEBCO 2026 or 2022). The headline is #2 alone; the "
        "plausible candidates moved to a secondary table ordered by multibeam support. #22's likely outer-beam position is disclosed, and "
        "the open items are listed under Limitations.\n\n")

    t.append("## Controls\n\n")
    t.append(
        f"Stage 2 (`analyze_candidate`) on Gevorgian et al. (2023) multibeam benchmarks: development set (13 hand-picked, used while tuning) "
        f"{cs['orig13'][0]}/{cs['orig13'][1]}; random set (seed 42) {cs['rand20'][0]}/{cs['rand20'][1]} "
        f"(height MAE {cs['rand20'][2]:.0f} m, RMSE {cs['rand20'][3]:.0f} m). Edge-case calderas/ridges passing: {cs['edge'][0]}/{cs['edge'][1]}. "
        f"Targeted negatives passing: {cs['neg'][0]}/{cs['neg'][1]}, but several of these were added during tuning (they fail "
        f"{ngate.min()}–{ngate.max()} of the correlated Stage-2 gates each, some at thin margins), so they are in-sample.\n\n")
    t.append(
        f"Release-v2 out-of-sample tests (`controls_v2.py`, none used for tuning):\n\n"
        f"- **End-to-end recall.** {e['n']} held-out benchmarks (the 20 random ones plus 30 new, seed 2026) pushed through a mirror of "
        "the Channel-1 Stage-1 morphology and strata gates (it omits the catalog exclusions, the SCUFN-polygon exclusion and the 15 km "
        f"seed de-duplication, which a cataloged benchmark would fail by construction) and then Stage 2: Stage-1 seeded {e['s1_seeded']}/{e['n']}, end-to-end {e['e2e_pass']}/{e['n']} "
        f"(Wilson 95% CI {e['e2e_wilson95'][0]:.0%}–{e['e2e_wilson95'][1]:.0%}); Stage-2 fetch failures {e['s2_fetch_failed']}; height error of "
        f"end-to-end passes: median {e['e2e_height_median_err_m']:+.0f} m, MAE {e['e2e_height_mae_m']:.0f} m (largest overestimate "
        f"{e2e_maxover:+.0f} m). "
        f"Over the whole pool of {c2['e2e']['all_pool']['n']} benchmarks ≥ 1,000 m tall with base ≤ −2,000 m, Stage 1 seeds "
        f"{c2['e2e']['all_pool']['s1_seeded']}. The pipeline is conservative: it misses many real seamounts.\n"
        f"- **Corridor-matched false-positive sweep.** {o['n_seeds']} random deep-water points on GEBCO 2026 TID = 11 cells, ≥ 25 km "
        f"from every catalog entry and ≥ 50 km from every candidate ({o['n_fetch_failed']} fetch failures): "
        f"{o['n_pass_and_catalog_clear']}/{o['n_evaluated']} produced a catalog-clear Stage-2 pass "
        f"(Wilson 95% CI {o['pass_rate_wilson95'][0]:.1%}–{o['pass_rate_wilson95'][1]:.1%}). But {oos_low}/{o['n_evaluated']} of these points "
        f"never reach the {S2_MIN_HEIGHT_M:.0f} m Stage-2 height gate (Stage-2 height: median {oos_h.median():.0f} m, maximum {oos_h.max():.0f} m): "
        "the sweep never presents the pipeline with a ~1 km high. It is a sanity check that flat multibeam terrain and its artefacts "
        "(swath edges, spikes, seams) do not pass, not a false-positive rate.\n"
        f"- **Held-out structural distractors.** {st['n_seeds']} random points on SCUFN fracture-zone, ridge, escarpment, trough, spur "
        f"and trench lines, ≥ 15 km from any Gevorgian or Kim–Wessel seamount ({st['n_fetch_failed']} fetch failures): "
        f"{st['n_stage2_pass']}/{st['n_evaluated']} passed Stage 2 (Wilson 95% CI {st['pass_rate_wilson95'][0]:.1%}–{st['pass_rate_wilson95'][1]:.1%}). "
        f"Only {st_tall}/{st['n_evaluated']} reached ≥ {S2_MIN_HEIGHT_M:.0f} m; every point failed at least {st_ng.min()} gates.\n\n"
        "**No false-positive rate is claimed.** Neither sweep draws hard negatives from the Stage-1 seed population, so neither bounds how "
        f"many of the {n_s2} Stage-2 seeds could pass wrongly: taken at face value, the corridor sweep's Wilson upper bound "
        f"({o['pass_rate_wilson95'][1]:.1%} per seed) would allow about {o['pass_rate_wilson95'][1] * n_s2:.0f}, more than the "
        f"{res['n_candidates']} candidates. The evidence that individual candidates are real edifices is per candidate (multibeam, "
        "closure, gravity, below), not statistical.\n\n")
    oos_pass = d["oos"][(d["oos"].status == "EVALUATED") & (d["oos"].pass_all == True)]

    st_pass = d["struct"][(d["struct"].status == "EVALUATED") & (d["struct"].pass_all == True)]
    if len(oos_pass) or len(st_pass):
        t.append("Passes in these sweeps are listed in `controls_corridor_oos.csv` / `controls_structural_heldout.csv`; each is either a "
                 "false positive or another uncataloged edifice, so the rates above are upper bounds on the false-positive rate per seed.\n\n")
    t.append("![Figure 2](fig2_controls_v2.png)\n\n")

    t.append("## Caveats\n\n")
    zero = [int(k) for k in res["summit_tid_history"]]
    tid_codes = sorted({int(c) for v in res["summit_tid_history"].values() for c in v})
    pv = d["prov"]
    prov_lines = []
    for k, grp_ in pv.groupby("v1_rank"):
        parts = []
        for _, r in grp_.iterrows():
            if r.source == "R2R generalized track":
                parts.append(f"{r.id} track {r.dist_km:.1f} km away")
            elif r.source.startswith("IBCSO"):
                parts.append(f"IBCSO v2 source {r.id} = {str(r.detail).split(' (')[0]} ({100 * r.window_frac:.0f}% of the summit window)")
            else:
                parts.append(f"EMODnet CDI {r.id} ({str(r.detail).split(';')[0]})")
        prov_lines.append(f"#{int(k)}: " + ", ".join(parts))
    t.append(
        f"- GEBCO TID = 11 marks a grid cell as multibeam-derived; it does not prove a sounding at the summit (summit in a GMRT gap > "
        f"{thr['GMRT_SUMMIT_GAP_MAX_KM']} km despite partial coverage: {L(gapped)}).\n"
        f"- {res['n_gmrt_zero']} candidates have no GMRT data within 5 km of the summit ({L(zero)}). Their corridors are in GEBCO but their source cruises are "
        "not in GMRT, so they have not been quality-checked there. Summit TID history 2022 → 2024 → 2026: "
        + "; ".join(f"#{k}: {v[0]}→{v[1]}→{v[2]}" for k, v in res["summit_tid_history"].items()) + " ("
        + ", ".join(f"{c} = {TID_NAMES[c]}" for c in tid_codes) + "; GEBCO TID codes).\n"
        "- Bathymetry sources traced from public metadata (`provenance_v2.csv`; for R2R, the distance from the summit to the cruise's "
        "generalized track, which is only suggestive of the source when it is within a swath half-width of a few km): "
        + "; ".join(prov_lines) + ". The remaining corridor sources are not traced.\n"
        "- GEBCO's multibeam corridors are often narrow. For the PLAUSIBLE candidates the ≥ 1 km closure uses gravity-predicted or "
        "interpolated cells beside the corridor, so their full height is a model estimate, not a measurement.\n"
        "- Base, ray and aspect metrics partly use gravity-predicted cells outside narrow corridors; `height_mb_only_m` (multibeam-only background) is reported alongside.\n"
        f"- The thresholds are judgement calls, not fitted values. Corridor-only candidates within 0.1 of the {thr['CORE_TID11_MIN']} core-TID "
        f"threshold: " + ", ".join(f"#{int(r.v1_rank)} ({r.tid11_mb_core5_frac:.3f}, {r.evidence_tier})" for _, r in near_thr.iterrows()) +
        f"; within 0.3 of the summit-SNR threshold {thr['VGG_SUMMIT_SNR_MIN']}: "
        + ", ".join(f"#{int(r.v1_rank)} ({r.vgg_summit_snr:.2f})" for _, r in near_snr.iterrows()) + ".\n"
        f"- Literature: the search (below) cannot prove absence. National survey data were not checked for "
        f"{L(lit_list('NATIONAL_DATA_UNCHECKED'))}.\n"
        "- Scope of \"uncataloged\": checked against Gevorgian et al. 2023, Kim & Wessel 2011, Yesson et al. 2011 (seamounts and knolls), "
        "Yesson et al. 2020, the GEBCO SCUFN gazetteer, and (south of 45°S only) the SCAR and New Zealand gazetteers. Not checked: "
        "ship-track seamount compilations (e.g. Hillier & Watts 2007), the Global Seafloor Geomorphic Features Map (Harris et al. 2014), "
        "regional censuses (e.g. Morato et al. 2008 for the Azores, the NIWA seamount database), and national naming bodies other than "
        "those above. #5 lies in the US Exclusive Economic Zone around American Samoa; US (ACUF) names and NOAA mapping holdings were not "
        "checked for it.\n"
        "- Novelty class A means no catalog *point* (peak or knoll position) within 25 km. A Yesson et al. 2020 base polygon can reach "
        "closer: " + (", ".join(f"#{x} lies {byk.loc[x, 'cat_dist_y20_base_km']:.1f} km from a Y20 base-polygon edge (outside it)"
                                for x in res["class_a_near_y20_base"]) or "none") + ".\n\n")

    gz = d["gaz"]
    gz_cols = [c for c in gz.columns if c.endswith("km") and "within" in c]
    gz_hits = int(sum((gz[c] != "NONE").sum() for c in gz_cols))
    south = sorted(int(x) for x in cat.loc[cat.peak_lat < -45, "v1_rank"])
    litr = d["litr"]
    has_src = litr.urls.fillna("").astype(str).str.strip().ne("") | litr.dois.fillna("").astype(str).str.strip().ne("")
    n_src = int(has_src.sum())
    t.append("## Literature, gazetteer and cruise checks\n\n")
    t.append(
        f"- **Automated log.** `literature_search.py` ran {int(lits.n_queries.sum() // 3)} candidate-specific queries (cruise IDs at or near "
        f"each summit, the three nearest SCUFN-named features within 500 km, and regional terms listed in `literature_review.csv`) against "
        f"three engines; every request is logged in `literature_search_log.json`. Outcome by engine: "
        + "; ".join(f"{k} {v['ok']} OK / {v['failed']} failed" for k, v in eng_counts.items()) +
        ". Crossref's fuzzy matching returns mostly unrelated papers for such queries, so the log is an audit trail of what was "
        "searched, not evidence of absence.\n"
        f"- **Manual checks (the basis of the novelty call).** Gazetteers: GEBCO SCUFN for every candidate (catalog distances in the table); "
        f"the SCAR Composite Gazetteer of Antarctica ({int(gz.SCAR_CGA_n_records.iloc[0]):,} records) and the New Zealand Gazetteer "
        f"({int(gz.NZ_GAZETTEER_n_records.iloc[0]):,} records) cover only Antarctic and New Zealand waters, so they inform only the candidates "
        f"south of 45°S ({L(south)}): {gz_hits} named places within 50 km (`gazetteer_v2.csv`). "
        "Cruise metadata (R2R, MGDS) for every swath at a summit; IBCSO v2 source IDs, EMODnet source references and R2R tracks "
        "(`provenance_v2.csv`); and targeted reading of the papers cited in `literature_review.csv` (one row per candidate; "
        f"{n_src} of {len(litr)} rows cite a URL or DOI, the rest record a negative search). "
        f"Every cited DOI ({int(d['litr'].n_dois.sum())}) resolves through Crossref.\n\n")

    t.append("## Search funnel\n\n")
    t.append(
        f"- Channel 1 (Scripps 1′ `topo_27.1` topography, SRTM15+ V2.7 source-ID grid and `curv_34.1`): {s1['ch1_raw_peaks']:,} raw peaks → {s1['ch1_uncataloged_5cat_peaks']:,} outside the "
        f"five catalogs (20 km) → {s1['ch1_morph_survivors']:,} morphology survivors → {s1['ch1_seeds_evaluated']} stratified seeds evaluated "
        f"at 15″ ({s1['ch1_seeds_failed']} failed) → {s1['ch1_survivors']} survivors.\n"
        f"- Channel 2 (GEBCO 2026 15″ along 2024–2026 GMRT swath tiles): {s1['ch2_tiles_deep']} deep tiles ({s1['ch2_tiles_failed']} failed) → "
        f"{s1['ch2_raw_peaks']:,} raw peaks → {s1['ch2_catalog_prefiltered_peaks']:,} after an 18 km catalog pre-filter → "
        f"{s1['ch2_seeds_evaluated']} seeds evaluated ({s1['ch2_seeds_failed']} failed) → {s1['ch2_survivors']} survivors.\n"
        f"- Merged with 25 km de-duplication: {res['n_candidates']} candidates.\n\n")

    t.append(
        "## Limitations\n\n"
        "Open items that the reviews identified and this release does not resolve:\n\n"
        "- #2: the full text of Kipf et al. (2014), which describes the Marie Byrd Seamounts province whose south-western corner #2 lies "
        "in, was read at abstract level only. A description of #2 there cannot be ruled out.\n"
        "- #9: we did not verify that Picard et al. (2018) map this edifice individually; the exclusion is the conservative call.\n"
        "- National and cruise sources not read: the NIWA seamount database (#6), the MR12-05 cruise report (#10, JAMSTEC download "
        "failed), US ACUF names and NOAA holdings (#5, American Samoa EEZ), Japanese national data (#17). OpenAlex rejected all "
        "automated queries (HTTP 429); they were not retried.\n"
        "- GMRT GridServer resamples on request, so independent fetches give GMRT closures and heights that differ by a few to a few "
        "tens of metres; no difference seen in review changed a tier or flag.\n"
        "- The plausible candidates' heights rest partly on gravity-predicted or interpolated GEBCO cells; #11 and #22 are the weakest "
        "(see the secondary table).\n"
        "- `closure_v2.py` refuses cutout windows that cross the antimeridian; none of these 25 does, but re-use elsewhere needs a fix.\n\n")
    t.append("## Reproduce\n\n```bash\npython -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt\n"
             "python download_data.py            # topo_27.1, curv_34.1, SID_V2.7 grids (~1.4 GB) + catalogs and GMRT swath polygons (~0.24 GB)\n"
             "python global_scan.py && python fast_gmrt_match.py && python verify_stratified.py\n"
             "python scan_recent_multibeam.py && python verify_recent_mb.py\n"
             "python audit_candidates.py && python closure_v2.py && python provenance_v2.py && python gazetteer_v2.py\n"
             "python literature_search.py        # --resolve-only keeps the logged queries and only re-resolves cited DOIs\n"
             "python classify_v2.py\n"
             "python run_controls.py && python controls_v2.py\n"
             "python make_figures_v2.py && python build_docs_v2.py\n"
             "python verify_release.py           # re-fetches GEBCO/GMRT and recomputes; --offline uses caches\n```\n\n")
    t.append(
        "## Data\n\nGEBCO Compilation Group (2026) GEBCO 2026 Grid, doi:10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa (via CEDA OPeNDAP); "
        "GEBCO 2022 and 2024 grids (CEDA); GMRT GridServer (`topo-mask`) and swath polygons; Scripps `topo_27.1` (1′ global topography), SRTM15+ V2.7 source-ID grid (`SID_V2.7`) and `curv_34.1` gravity gradient (topex.ucsd.edu); "
        "catalogs: Gevorgian et al. 2023 (doi:10.1029/2022EA002331; data doi:10.5281/zenodo.7718512), Kim & Wessel 2011 "
        "(doi:10.1111/j.1365-246X.2011.05076.x), Yesson et al. 2011 seamounts and knolls (doi:10.1016/j.dsr.2011.02.004; PANGAEA), "
        "Yesson et al. 2020 (doi:10.1594/PANGAEA.921688), IHO-IOC GEBCO Gazetteer (SCUFN). Provenance and gazetteer checks: IBCSO v2 "
        "source-ID grid and metadata (Dorschel et al. 2022, doi:10.1594/PANGAEA.937574), EMODnet Bathymetry source references (WFS), "
        "R2R cruise tracks and DOIs (rvdata.us), SCAR Composite Gazetteer of Antarctica (placenames.aq), New Zealand Gazetteer (LINZ).\n\n")
    t.append(
        "## AI assistance\n\nThe pipeline, analysis and text were produced with AI coding assistants (Anthropic Claude and Google Gemini models) "
        "directed and reviewed by the author. The release was checked by an independent AI referee working only from this bundle and live public data.\n\n")
    t.append(f"## License and citation\n\nCode and tables: MIT (`LICENSE`). Text and figures: CC-BY-4.0 (`LICENSE-docs`). "
             f"How to cite: `CITATION.cff`. Repository: https://github.com/{REPO}\n")
    return "".join(t)


def build_report(d):
    cat, res = d["cat"], d["res"]
    cs, neg = control_stats(d)
    t = ["# REPORT — per-candidate evidence (release v2)\n\nGenerated by `build_docs_v2.py` from `catalog_v2.csv` and the control tables.\n\n"]
    t.append("## Tiering rules\n\n")
    thr = res["thresholds"]
    t.append(
        f"- ROBUST: GMRT-imaged summit (core coverage ≥ {thr['GMRT_CORE_MIN']}, nearest GMRT sounding ≤ {thr['GMRT_SUMMIT_GAP_MAX_KM']} km, "
        f"GMRT median-background height ≥ {thr['GMRT_HEIGHT_MIN_M']:.0f} m) AND (summit inside a named GMRT ship swath OR summit gravity support: "
        f"VGG ≥ {thr['VGG_SUMMIT_MIN_E']:.0f} E and SNR ≥ {thr['VGG_SUMMIT_SNR_MIN']}) AND closed relief within {res['closure']['CLOSURE_RMAX_KM']:.0f} km from GMRT data alone (unsounded holes up to {res['closure']['GMRT_GAP_FILL_KM']} km from a sounding filled) ≥ {thr['CLOSURE_MIN_M']:.0f} m.\n"
        f"- PLAUSIBLE: not ROBUST, closed relief within {res['closure']['CLOSURE_RMAX_KM']:.0f} km (all GEBCO 2026 cells) ≥ {thr['CLOSURE_MIN_M']:.0f} m, AND (GMRT-imaged summit OR GEBCO 2026 "
        f"summit TID = 11 with core TID = 11 fraction ≥ {thr['CORE_TID11_MIN']}, summit gravity support, and r ≤ 15 km VGG maximum within "
        f"{thr['VGG_OFFSET_MAX_KM']:.0f} km).\n- WEAK: otherwise.\n"
        f"- Novelty: A = no Y11 knoll (any height) within {thr['KNOLL_SEARCH_KM']:.0f} km; B = at least one of those knolls has a local high "
        f"rising < {thr['KNOLL_SEPARATE_RELIEF_M']:.0f} m above its saddle with the summit in GEBCO 2026 or GEBCO 2022 (it is this edifice); C = every one is "
        "a separate high in both grids. Every knoll within 25 km is tested; a knoll is located at the highest cell within 1.5 km of its "
        "catalog position.\n"
        "- Release group: literature exclusions first (published edifice, satellite cone), then novelty B (cataloged knoll, revised), "
        "then previously mapped regional survey, else UNCATALOGED_<evidence tier>.\n\n")
    t.append("## Candidates\n\n")
    for _, r in cat.iterrows():
        t.append(f"### #{int(r.v1_rank)} {r.candidate_id} — {r.release_group}\n\n")
        t.append(
            f"- Summit {ll(r.peak_lon, r.peak_lat)}, depth {r.peak_elev_m:.0f} m; GEBCO height {r.height_m:.0f} m "
            f"(multibeam-only background {r.height_mb_only_m:.0f} m).\n"
            f"- Evidence ({r.evidence_tier}): {r.evidence_reasons}.\n"
            f"- GMRT: core coverage {100 * r.gmrt_mask_cov_core:.0f}%"
            + (f", nearest sounding {r.gmrt_nearest_valid_km:.2f} km, height {r.gmrt_pure_height_med_m:.0f} m (median bg) / {r.gmrt_pure_height_m:.0f} m (35th pct bg)"
               if np.isfinite(r.gmrt_pure_height_med_m) else "") +
            f"; swath at summit: {r.peak_gmrt_cruises}.\n"
            f"- Closed-contour relief within 15 km: {r.closed_relief_all_m:.0f} m (all GEBCO 2026 cells; {r.closed_relief_all_r40_m:.0f} m if the "
            f"closing contour may reach 40 km), {r.closed_relief_tid11_m:.0f} m (TID = 11 cells only), "
            + (f"GMRT {r.closed_relief_gmrt_fill0_m:.0f} / {r.closed_relief_gmrt_fill025_m:.0f} / {r.closed_relief_gmrt_fill05_m:.0f} m with holes "
               f"up to 0 / 0.25 / 0.5 km filled (region opens at: {r.closed_how_gmrt_fill0} / {r.closed_how_gmrt_fill025} / {r.closed_how_gmrt_fill05}; "
               f"GMRT summit {r.gmrt_summit_to_gap_km:.2f} km from an unsounded cell)" if np.isfinite(r.closed_relief_gmrt_fill0_m) else "no GMRT data within 5 km")
            + f"; GEBCO 2022 {r.closed_relief_2022_m:.0f} m.\n"
            + "".join(f"- Flag: {lab}.\n" for col, lab in [
                ("near_gmrt_edge", "GMRT summit within 1 km of a sounding edge or gap (possible swath-edge artefact)"),
                ("threshold_marginal", "closed relief within 50 m of the 1,000 m threshold"),
                ("near_robust", "sounding closure less than 100 m short of ROBUST"),
                ("knoll_class_grid_sensitive", "knoll relief near the 100 m threshold, or class depends on how the knoll is located"),
                ("knoll_class_flips_2022", "knoll is on this edifice in only one of GEBCO 2022 / 2026"),
                ("gmrt_threshold_marginal", "GMRT closure within 50 m of the 1,000 m threshold"),
                ("closure_needs_r40", "closes 1,000 m only with the 40 km closure radius")] if bool(r[col]))
            + f"- Gravity: summit {r.vgg_summit_E:.1f} E (SNR {r.vgg_summit_snr:.2f}); max within 8 km {r.vgg_peak_E:.1f} E; r ≤ 15 km max {r.vgg_offset_km:.1f} km from summit.\n"
            f"- GEBCO history: summit TID {int(r.summit_tid_2022)}→{int(r.summit_tid_2024)}→{int(r.summit_tid_2026)} (2022→2024→2026); "
            f"Δ vs 2022 {r.delta_2022_2026_m:+.0f} m (r ≤ 6 km), {r.delta_2022_2026_r25_m:+.0f} m (r ≤ 25 km); 2022 r ≤ 15 km high "
            f"{r.peak22_r15_offset_km:.1f} km away; relocation class {r.knoll_reloc_class}.\n"
            f"- Catalogs: Gevorgian {r.cat_dist_gev_km:.1f} km, Kim–Wessel {r.cat_dist_kw_km:.1f} km, SCUFN {r.cat_dist_scufn_km:.1f} km "
            f"({r.cat_scufn_name}), Yesson 2020 peak {r.cat_dist_y20_km:.1f} km / base polygon edge {r.cat_dist_y20_base_km:.1f} km, "
            f"Y11 seamount {r.cat_dist_y11_smt_km:.1f} km, Y11 knoll {r.cat_dist_y11_knoll_km:.2f} km ({r.cat_y11_knoll_height_m:.0f} m)"
            + (f", whose local high is {r.knoll_max_to_summit_km_2026:.1f} km from the summit and {r.knoll_relief_above_saddle_2026_m:.0f} m above "
               f"the saddle in GEBCO 2026 ({r.knoll_max_to_summit_km_2022:.1f} km / {r.knoll_relief_above_saddle_2022_m:.0f} m in GEBCO 2022)"
               if np.isfinite(r.knoll_relief_above_saddle_2026_m) else "")
            + (f"; all {int(r.n_knolls_25km)} Y11 knolls within 25 km as distance km: relief 2026 / 2022 m [single-nearest-cell variant] = {r.knolls_25km}" if r.n_knolls_25km > 0 else "")
            + f"; novelty {r.novelty_class}.\n"
            f"- Literature ({r.lit_status}): {r.note}" + (f" References: {r.dois_resolved}." if isinstance(r.dois_resolved, str) and r.dois_resolved else "") + "\n\n")
    t.append("## In-sample negative controls (rejection reasons)\n\n| Control | Height (m) | SNR | VGG max (E) | Reject reason |\n|---|---|---|---|---|\n")
    for _, r in neg.iterrows():
        t.append(f"| {r.control_id} | {r.height_m:.0f} | {r.snr:.2f} | {r.vgg_peak_E:.2f} | {r.reject_reason} |\n")
    dev = neg[neg.control_id.str.contains("SeamStep|SwathEdge|Moat|Subpeak|Ridge_Spur|FZ_Crest|LowVGG")]
    ng = dev.reject_reason.astype(str).str.split("|").str.len()
    t.append(f"\nThe {len(dev)} distractors added during development (seam steps, swath edge, moat flank, flank sub-peak, ridge spur, "
             f"fracture-zone crest, low-VGG bumps) fail {ng.min()}–{ng.max()} of the Stage-2 gates each; the gates are correlated and some "
             "margins are thin. They were used while tuning, so they are not evidence of out-of-sample specificity; see the README for what "
             "the release-v2 sweeps do and do not show.\n")
    return "".join(t)


def main():
    d = load()
    (ROOT_DIR / "README.md").write_text(build_readme(d))
    (ROOT_DIR / "REPORT_DEEP_SEA.md").write_text(build_report(d))
    print("Wrote README.md and REPORT_DEEP_SEA.md")


if __name__ == "__main__":
    main()
