"""Release-v2 out-of-sample controls (written after referee round 1; none of these sets was used for tuning).

1. End-to-end recall: Gevorgian et al. (2023) multibeam benchmarks pushed through a mirror of the Channel-1
   Stage-1 gates (raw 1' peak -> quick_1m_morphology -> pre-GMRT filter -> S1..S4 strata) and then Stage 2
   (analyze_candidate seeded at the Stage-1 peak). The mirror omits the catalog exclusions, the SCUFN-polygon
   exclusion and the 15 km seed de-duplication, because every benchmark is cataloged by construction.
2. Corridor-matched false-positive sweep: random deep-water points that sit on a GEBCO 2026 TID=11 cell and are
   >= 25 km from every catalog entry and >= 50 km from every release candidate.
3. Held-out structural distractors: random points on SCUFN fracture-zone / ridge / escarpment / trough / spur /
   trench line features, >= 15 km from any Gevorgian or Kim-Wessel seamount.

Every seed whose data fetch fails is logged with status FETCH_FAILED and excluded from denominators; it is
never counted as a rejection.

Outputs: controls_e2e_recall.csv, controls_corridor_oos.csv, controls_structural_heldout.csv,
controls_v2_summary.json
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

from analyzer import DATA_DIR, OceanDatasets, analyze_candidate, wrap_lon_180
from catalog_utils import CatalogMatcher, great_circle_km
from global_scan import compute_coarse_background, quick_1m_morphology
from verify_candidates import _point_in_poly_rings, load_gmrt_swath_index

ROOT_DIR = Path(__file__).resolve().parent
ORIG13 = [
    "SIO-00842", "SIO-00847", "SIO-00848", "SIO-00881", "SIO-00926", "SIO-01053", "SIO-01127",
    "SIO-01169", "SIO-02112", "SIO-02854", "SIO-04571", "SIO-04802", "SIO-04812",
]
STRUCT_TYPES = ("Fracture Zone", "Ridge", "Escarpment", "Trough", "Spur", "Trench")


# --------------------------------------------------------------------------------------------
# Stage-1 mirror
# --------------------------------------------------------------------------------------------
class Stage1Mirror:
    def __init__(self, swaths):
        t = xr.open_dataset(f"{DATA_DIR}/topo_27.1.nc")
        c = xr.open_dataset(f"{DATA_DIR}/curv_34.1.nc")
        s = xr.open_dataset(f"{DATA_DIR}/SID_V2.7.nc")
        self.topo = t["z"].values.astype(np.float32)
        self.curv = c["z"].values.astype(np.float32)
        self.lat = t["lat"].values
        self.lon = t["lon"].values
        self.sid = s["z"]
        self.lat_sid = s["lat"].values
        self.lon_sid = s["lon"].values
        bg = compute_coarse_background(self.topo, factor=4)
        rel = self.topo - bg
        is_max = ndimage.maximum_filter(self.topo, size=7, mode=("nearest", "wrap")) == self.topo
        lat_mask = (np.abs(self.lat) <= 75.0)[:, None]
        # identical to global_scan.py cand_mask
        self.raw = is_max & lat_mask & (self.topo <= -150.0) & (bg <= -1400.0) & (rel >= 700.0)
        self.swaths = swaths

    def gmrt_year(self, lo, la):
        """Max GMRT swath year containing the point (0 if none) - mirrors fast_gmrt_match.py."""
        yr_max = 0
        hit = False
        for bbox, rings, cr, *rest in self.swaths:
            if not (bbox[1] - 0.05 <= la <= bbox[3] + 0.05):
                continue
            if not ((bbox[0] - 0.05 <= lo <= bbox[2] + 0.05) or (bbox[0] - 0.05 <= lo + 360 <= bbox[2] + 0.05)):
                continue
            if _point_in_poly_rings(lo, la, rings):
                hit = True
                yr = int(rest[2]) if len(rest) >= 3 else 0
                yr_max = max(yr_max, yr)
        return hit, yr_max

    def evaluate(self, lo, la, search_km=6.0):
        lo = float(wrap_lon_180(lo))
        iy0 = int(np.argmin(np.abs(self.lat - la)))
        ix0 = int(np.argmin(np.abs(wrap_lon_180(self.lon) - lo)))
        ny, nx = self.topo.shape
        cos_p = max(np.cos(np.radians(la)), 0.15)
        dy = int(np.ceil(search_km / 1.853)) + 1
        dx = int(np.ceil(search_km / (1.853 * cos_p))) + 1
        best = None
        for yy in range(max(0, iy0 - dy), min(ny, iy0 + dy + 1)):
            for xx0 in range(ix0 - dx, ix0 + dx + 1):
                xx = xx0 % nx
                if not self.raw[yy, xx]:
                    continue
                if great_circle_km(lo, la, float(wrap_lon_180(self.lon[xx])), float(self.lat[yy])) > search_km:
                    continue
                if best is None or self.topo[yy, xx] > self.topo[best[0], best[1]]:
                    best = (yy, xx)
        out = {"s1_raw_peak": best is not None, "s1_morph": False, "s1_stratum": "NONE",
               "s1_lon": np.nan, "s1_lat": np.nan, "s1_height_1m_m": np.nan}
        if best is None:
            return out
        m = quick_1m_morphology(self.topo, self.curv, self.lat, self.lon, best[0], best[1])
        if m is None:
            return out
        out["s1_morph"] = True
        lo1, la1 = float(wrap_lon_180(m["lon"])), float(m["lat"])
        out.update({"s1_lon": lo1, "s1_lat": la1, "s1_height_1m_m": m["height_1m_m"]})
        sy = int(np.argmin(np.abs(self.lat_sid - la1)))
        sx = int(np.argmin(np.abs(((self.lon_sid - lo1 + 180.0) % 360.0) - 180.0)))
        xs_s = (np.arange(sx - 20, sx + 21)) % len(self.lon_sid)
        sid_frac = float(np.mean(np.asarray(self.sid[max(0, sy - 20):sy + 21, :])[:, xs_s] > 0))
        core = (m["height_1m_m"] >= 1000 and m["peak_1m_m"] <= -1000 and m["bg_1m_m"] <= -2500
                and m["ar_1m"] <= 2.10 and m["n_drop8_55"] >= 7)
        pre_gmrt = (m["height_1m_m"] >= 950 and m["peak_1m_m"] <= -800 and m["bg_1m_m"] <= -2500 and m["ar_1m"] <= 2.2)
        strata = []
        if pre_gmrt:
            hit, yr = self.gmrt_year(lo1, la1)
            if hit and yr >= 2022:
                strata.append("S1")
            if hit and yr < 2022 and m["peak_1m_m"] <= -1000 and m["bg_1m_m"] <= -2500 and m["ar_1m"] <= 2.1 and m["n_drop8_55"] >= 7:
                strata.append("S2")
        if core and sid_frac >= 0.30:
            strata.append("S3")
        if core and m["vgg_peak_E"] >= 15.0:
            strata.append("S4")
        out["s1_stratum"] = "+".join(strata) if strata else "NONE"
        return out


# --------------------------------------------------------------------------------------------
# Stage-2 worker (fetch failures are explicit)
# --------------------------------------------------------------------------------------------
def _stage2_worker(chunk):
    ds = OceanDatasets(use_opendap=True)
    out = []
    for key, lo, la in chunk:
        rec = {"key": key, "s2_seed_lon": lo, "s2_seed_lat": la}
        try:
            cut = ds.fetch_cutout(lo, la, half_km=65.0)
        except Exception as exc:  # explicit failure, never a silent rejection
            rec.update({"status": "FETCH_FAILED", "error": str(exc)[:200]})
            out.append(rec)
            continue
        res = analyze_candidate(cut, peak_search_km=6.0)
        rec["status"] = "EVALUATED"
        for k in ("pass_all", "reject_reason", "peak_lon", "peak_lat", "peak_elev_m", "height_m", "height_mb_only_m",
                  "snr", "aspect_ratio", "vgg_peak_E", "vgg_summit_E", "vgg_summit_snr", "peak_tid", "tid11_ann_frac"):
            rec[k] = res.get(k, np.nan)
        out.append(rec)
    return out


def run_stage2(jobs, n_workers=4):
    chunks = [jobs[i::n_workers] for i in range(n_workers)]
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for fut in as_completed([ex.submit(_stage2_worker, ch) for ch in chunks if ch]):
            rows.extend(fut.result())
    return {r["key"]: r for r in rows}


def catalog_clear(cm, lo, la, km=25.0):
    d_gev, i_gev, d_kw, _, d_sc, _, d_y20, _, d_y11s, _ = cm.batch_min_distances(np.array([lo]), np.array([la]))
    d_tk, _ = cm.batch_tall_knoll_distances(np.array([lo]), np.array([la]))
    r = float(cm.gev["radius_km"].values[i_gev[0]])
    return bool(d_gev[0] >= max(km, 1.5 * r) and d_kw[0] >= km and d_sc[0] >= km and d_y20[0] >= km
                and d_y11s[0] >= km and d_tk[0] >= km)


def ch1_post_filter(cm, lo, la):
    """Same catalog filter verify_stratified.py applies to a Stage-2 survivor."""
    cat = cm.inspect_point(lo, la)
    ok = not (cat["inside_scufn_poly"] or cat["dist_scufn_km"] < 25.0 or cat["gev_min_15r_margin_km"] < 0.0
              or cat["dist_kw_km"] < 25.0 or cat["inside_y20_base"] or cat["dist_y20_km"] < 25.0
              or cat["dist_y11_smt_km"] < 25.0 or cat["dist_y11_tall_knoll_km"] < 25.0)
    return ok, cat


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# --------------------------------------------------------------------------------------------
def e2e_recall(s1, cm, n_new=30):
    xl = pd.read_excel(ROOT_DIR / "data_catalogs/gevorgian2023/SIO_Seamounts/Methods/smtdata_739.xlsx")
    pool = xl[(xl["actual_height"] >= 1000.0) & (xl["base_depth"] <= -2000.0)].copy()
    rand20 = pool[~pool["seamount_name"].isin(ORIG13)].sample(n=20, random_state=42)["seamount_name"].tolist()
    rest = pool[~pool["seamount_name"].isin(ORIG13 + rand20)]
    new30 = rest.sample(n=n_new, random_state=2026)["seamount_name"].tolist()
    rows = []
    for _, r in pool.iterrows():
        nm = r["seamount_name"]
        grp = "orig13_dev" if nm in ORIG13 else ("rand20" if nm in rand20 else ("new30" if nm in new30 else "pool_other"))
        lo, la = float(wrap_lon_180(r["central_longitude"])), float(r["central_latitude"])
        rec = {"benchmark": nm, "group": grp, "lon": lo, "lat": la, "ref_height_m": float(r["actual_height"]),
               "ref_base_m": float(r["base_depth"])}
        rec.update(s1.evaluate(lo, la))
        rows.append(rec)
    df = pd.DataFrame(rows)
    held = df[df["group"].isin(["rand20", "new30"])]
    jobs = []
    for _, r in held.iterrows():
        if r["s1_stratum"] != "NONE":
            jobs.append((r["benchmark"], float(r["s1_lon"]), float(r["s1_lat"])))
        jobs.append((r["benchmark"] + "|center", float(r["lon"]), float(r["lat"])))
    res = run_stage2(jobs)
    for c in ("s2_center_status", "s2_center_pass", "s2_center_height_m", "s2_s1seed_status", "s2_s1seed_pass",
              "s2_s1seed_height_m", "s2_s1seed_reject"):
        df[c] = np.nan
    df = df.astype({c: object for c in df.columns if c.startswith("s2_")})
    for i, r in df.iterrows():
        if r["group"] not in ("rand20", "new30"):
            continue
        rc = res.get(r["benchmark"] + "|center")
        if rc:
            df.at[i, "s2_center_status"] = rc["status"]
            df.at[i, "s2_center_pass"] = bool(rc.get("pass_all", False)) if rc["status"] == "EVALUATED" else np.nan
            df.at[i, "s2_center_height_m"] = rc.get("height_m", np.nan)
        rs = res.get(r["benchmark"])
        if rs:
            df.at[i, "s2_s1seed_status"] = rs["status"]
            df.at[i, "s2_s1seed_pass"] = bool(rs.get("pass_all", False)) if rs["status"] == "EVALUATED" else np.nan
            df.at[i, "s2_s1seed_height_m"] = rs.get("height_m", np.nan)
            df.at[i, "s2_s1seed_reject"] = rs.get("reject_reason", "")
    df["e2e_pass"] = (df["s1_stratum"] != "NONE") & (df["s2_s1seed_pass"] == True)
    return df


def corridor_oos(cm, ds, cand, n_target=100, seed=7, max_draws=60000):
    rng = np.random.default_rng(seed)
    topo = ds.topo
    lat_t = topo.coords["lat"].values
    lon_t = topo.coords["lon"].values
    tv = topo.values
    tid = ds.gebco_tid
    chosen, n_draw, n_deep_clear, n_tid_query_fail = [], 0, 0, 0
    tid_hist = {}
    while len(chosen) < n_target and n_draw < max_draws:
        n_draw += 1
        la = float(np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(-60)), np.sin(np.radians(60))))))
        lo = float(rng.uniform(-180, 180))
        iy = int(np.argmin(np.abs(lat_t - la)))
        ix = int(np.argmin(np.abs(wrap_lon_180(lon_t) - lo)))
        if float(tv[iy, ix]) > -3000.0:
            continue
        if any(great_circle_km(lo, la, a, b) < 50.0 for a, b in cand):
            continue
        if any(great_circle_km(lo, la, a, b) < 50.0 for a, b in chosen):
            continue
        if not catalog_clear(cm, lo, la):
            continue
        n_deep_clear += 1
        try:
            t = int(tid.sel(lat=la, lon=lo, method="nearest").values)
        except Exception:
            n_tid_query_fail += 1
            continue
        tid_hist[t] = tid_hist.get(t, 0) + 1
        if t == 11:
            chosen.append((lo, la))
    print(f"[OOS] draws={n_draw} deep+clear={n_deep_clear} tid_hist={tid_hist} chosen={len(chosen)}", flush=True)
    jobs = [(f"OOS_{i + 1:03d}", lo, la) for i, (lo, la) in enumerate(chosen)]
    res = run_stage2(jobs)
    rows = []
    for key, lo, la in jobs:
        r = dict(res[key])
        r["oos_id"] = key
        if r["status"] == "EVALUATED" and r.get("pass_all"):
            ok, cat = ch1_post_filter(cm, float(r["peak_lon"]), float(r["peak_lat"]))
            r["ch1_catalog_ok"] = ok
        else:
            r["ch1_catalog_ok"] = np.nan
        rows.append(r)
    meta = {"draws": n_draw, "deep_catalog_clear": n_deep_clear, "tid_query_failures": n_tid_query_fail,
            "tid_histogram_of_deep_clear_points": {str(k): v for k, v in sorted(tid_hist.items())}}
    return pd.DataFrame(rows), meta


def structural_heldout(cm, ds, n_target=60, seed=11):
    rng = np.random.default_rng(seed)
    scufn = json.load(open(ROOT_DIR / "data_catalogs/scufn_gazetteer.json"))
    lines = []
    for ft in scufn.get("Line_Features", []):
        ty = str(ft.get("properties", {}).get("TYPE", ""))
        g = ft.get("geometry") or {}
        if ty in STRUCT_TYPES and g.get("type") == "LineString" and len(g.get("coordinates", [])) >= 2:
            lines.append((ty, str(ft["properties"].get("NAME", "")), np.asarray(g["coordinates"], dtype=float)))
    topo = ds.topo
    lat_t = topo.coords["lat"].values
    lon_t = topo.coords["lon"].values
    tv = topo.values
    chosen, n_draw = [], 0
    while len(chosen) < n_target and n_draw < 20000:
        n_draw += 1
        ty, nm, co = lines[int(rng.integers(0, len(lines)))]
        k = int(rng.integers(0, len(co) - 1))
        f = float(rng.uniform())
        lo = float(wrap_lon_180(co[k, 0] + f * (wrap_lon_180(co[k + 1, 0] - co[k, 0]))))
        la = float(co[k, 1] + f * (co[k + 1, 1] - co[k, 1]))
        if abs(la) > 65:
            continue
        iy = int(np.argmin(np.abs(lat_t - la)))
        ix = int(np.argmin(np.abs(wrap_lon_180(lon_t) - lo)))
        if float(tv[iy, ix]) > -2500.0:
            continue
        d_gev, _, d_kw, *_ = cm.batch_min_distances(np.array([lo]), np.array([la]))
        if d_gev[0] < 15.0 or d_kw[0] < 15.0:
            continue
        if any(great_circle_km(lo, la, a, b) < 40.0 for _, _, a, b in chosen):
            continue
        chosen.append((ty, nm, lo, la))
    jobs = [(f"STRUCT_{i + 1:03d}", lo, la) for i, (_, _, lo, la) in enumerate(chosen)]
    res = run_stage2(jobs)
    rows = []
    for (ty, nm, lo, la), (key, _, _) in zip(chosen, jobs):
        r = dict(res[key])
        r.update({"struct_id": key, "feature_type": ty, "feature_name": nm})
        if r["status"] == "EVALUATED" and r.get("pass_all"):
            d_gev, _, d_kw, *_ = cm.batch_min_distances(np.array([float(r["peak_lon"])]), np.array([float(r["peak_lat"])]))
            r["pass_dist_gev_km"], r["pass_dist_kw_km"] = float(d_gev[0]), float(d_kw[0])
        rows.append(r)
    return pd.DataFrame(rows), {"draws": n_draw, "n_lines": len(lines)}


def main():
    which = sys.argv[1:] or ["e2e", "oos", "struct"]
    cm = CatalogMatcher()
    ds = OceanDatasets(use_opendap=True)
    sum_path = ROOT_DIR / "controls_v2_summary.json"
    summ = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    cand = pd.read_csv(ROOT_DIR / "candidates_v1_input.csv")[["peak_lon", "peak_lat"]].values.tolist()

    if "e2e" in which:
        swaths = load_gmrt_swath_index()
        s1 = Stage1Mirror(swaths)
        df = e2e_recall(s1, cm)
        df.to_csv(ROOT_DIR / "controls_e2e_recall.csv", index=False)
        out = {}
        for g, sub in [("all_pool", df), ("orig13_dev", df[df.group == "orig13_dev"]),
                       ("heldout50", df[df.group.isin(["rand20", "new30"])])]:
            out[g] = {"n": int(len(sub)), "s1_raw_peak": int(sub.s1_raw_peak.sum()), "s1_morph": int(sub.s1_morph.sum()),
                      "s1_seeded": int((sub.s1_stratum != "NONE").sum())}
        h = df[df.group.isin(["rand20", "new30"])]
        ev_c = h[h.s2_center_status == "EVALUATED"]
        out["heldout50"]["s2_center_evaluated"] = int(len(ev_c))
        out["heldout50"]["s2_center_pass"] = int((ev_c.s2_center_pass == True).sum())
        out["heldout50"]["s2_fetch_failed"] = int((h.s2_center_status == "FETCH_FAILED").sum())
        out["heldout50"]["e2e_pass"] = int(h.e2e_pass.sum())
        out["heldout50"]["e2e_wilson95"] = list(wilson(int(h.e2e_pass.sum()), int(len(h))))
        p = h[h.e2e_pass]
        err = (p.s2_s1seed_height_m.astype(float) - p.ref_height_m)
        out["heldout50"]["e2e_height_mae_m"] = float(err.abs().mean()) if len(p) else np.nan
        out["heldout50"]["e2e_height_median_err_m"] = float(err.median()) if len(p) else np.nan
        out["all_pool"]["s1_wilson95"] = list(wilson(int((df.s1_stratum != "NONE").sum()), int(len(df))))
        summ["e2e"] = out
        sum_path.write_text(json.dumps(summ, indent=2, default=float))
        print(json.dumps(out, indent=2, default=float), flush=True)

    if "oos" in which:
        df, meta = corridor_oos(cm, ds, cand)
        df.to_csv(ROOT_DIR / "controls_corridor_oos.csv", index=False)
        ev = df[df.status == "EVALUATED"]
        k = int(((ev.pass_all == True) & (ev.ch1_catalog_ok == True)).sum())
        meta.update({"n_seeds": int(len(df)), "n_evaluated": int(len(ev)), "n_fetch_failed": int((df.status != "EVALUATED").sum()),
                     "n_stage2_pass": int((ev.pass_all == True).sum()), "n_pass_and_catalog_clear": k,
                     "pass_rate_wilson95": list(wilson(k, int(len(ev)))),
                     "n_peak_tid11": int((ev.peak_tid == 11).sum())})
        summ["corridor_oos"] = meta
        sum_path.write_text(json.dumps(summ, indent=2, default=float))
        print(json.dumps(meta, indent=2, default=float), flush=True)

    if "struct" in which:
        df, meta = structural_heldout(cm, ds)
        df.to_csv(ROOT_DIR / "controls_structural_heldout.csv", index=False)
        ev = df[df.status == "EVALUATED"]
        k = int((ev.pass_all == True).sum())
        meta.update({"n_seeds": int(len(df)), "n_evaluated": int(len(ev)), "n_fetch_failed": int((df.status != "EVALUATED").sum()),
                     "n_stage2_pass": k, "pass_rate_wilson95": list(wilson(k, int(len(ev)))),
                     "by_type": ev.groupby("feature_type")["pass_all"].agg(["sum", "count"]).astype(int).to_dict(orient="index")})
        summ["structural_heldout"] = meta
        sum_path.write_text(json.dumps(summ, indent=2, default=float))
        print(json.dumps(meta, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
