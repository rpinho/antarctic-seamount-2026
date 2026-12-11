"""Unified deep audit of merged Stage 2 candidates: GMRT polygons/edges, pure topo-mask, historical TID/relocation test, literature exclusions, and tier assignment."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from analyzer import OceanDatasets, slice_lon_wrapped, wrap_lon_180
from catalog_utils import CatalogMatcher, great_circle_km, lonlat_to_xyz
from verify_candidates import (
    GEBCO_2022_TID_URL, GEBCO_2022_URL, GEBCO_2024_TID_URL, GEBCO_2024_URL,
    check_gmrt_cruises, check_gmrt_min_edge_km, fetch_gmrt_grid, load_gmrt_swath_index,
)

ROOT_DIR = Path(__file__).resolve().parent
HIST_CACHE_DIR = ROOT_DIR / "data_cache/gebco_hist"


V1_LABEL_COLUMNS = ["novelty_tier", "gold_mb_enclosed", "gold_vgg_aligned", "gold_tier", "evidence_class"]


def _fetch_hist_gebco(plo, pla, ds22=None, ds24=None, dst22=None, dst24=None):
    key = f"{plo:.4f}_{pla:.4f}".replace("-", "m")
    cpath = HIST_CACHE_DIR / f"hist_tid_{key}.npz"
    if cpath.exists():
        d = np.load(cpath)
        return {k: d[k] for k in d.files}
    if ds22 is None:
        ds22 = xr.open_dataset(GEBCO_2022_URL, engine="netcdf4")["elevation"]
    if ds24 is None:
        ds24 = xr.open_dataset(GEBCO_2024_URL, engine="netcdf4")["elevation"]
    if dst22 is None:
        dst22 = xr.open_dataset(GEBCO_2022_TID_URL, engine="netcdf4")["tid"]
    if dst24 is None:
        dst24 = xr.open_dataset(GEBCO_2024_TID_URL, engine="netcdf4")["tid"]
    cos_p = max(np.cos(np.radians(pla)), 0.15)
    dlat = 0.30
    dlon = 0.30 / cos_p
    s22 = slice_lon_wrapped(ds22.sel(lat=slice(pla - dlat, pla + dlat)), plo - dlon, plo + dlon).load()
    s24 = slice_lon_wrapped(ds24.sel(lat=slice(pla - dlat, pla + dlat)), plo - dlon, plo + dlon).load()
    t22 = slice_lon_wrapped(dst22.sel(lat=slice(pla - dlat, pla + dlat)), plo - dlon, plo + dlon).load()
    t24 = slice_lon_wrapped(dst24.sel(lat=slice(pla - dlat, pla + dlat)), plo - dlon, plo + dlon).load()
    payload = {
        "z22": s22.values.astype(np.float32),
        "tid22": t22.values.astype(np.int16),
        "la22": s22.coords["lat"].values.astype(np.float64),
        "lo22": wrap_lon_180(s22.coords["lon"].values).astype(np.float64),
        "z24": s24.values.astype(np.float32),
        "tid24": t24.values.astype(np.int16),
        "la24": s24.coords["lat"].values.astype(np.float64),
        "lo24": wrap_lon_180(s24.coords["lon"].values).astype(np.float64),
    }
    os.makedirs(HIST_CACHE_DIR, exist_ok=True)  # created on first write, not at import
    np.savez_compressed(cpath, **payload)
    return payload


def audit_one(row, ds, swaths, cm, ds22=None, ds24=None, dst22=None, dst24=None):
    plo, pla = float(row["peak_lon"]), float(row["peak_lat"])
    cut = ds.fetch_cutout(plo, pla, half_km=65.0)
    elev = cut["elev_hr"].astype(np.float64)
    lat_hr, lon_hr = cut["lat_hr"], cut["lon_hr"]
    cos_p = max(np.cos(np.radians(pla)), 0.15)

    iy_p = int(np.argmin(np.abs(lat_hr - pla)))
    ix_p = int(np.argmin(np.abs(wrap_lon_180(lon_hr) - plo)))
    dx_km, dy_km = np.meshgrid(wrap_lon_180(lon_hr - plo) * 111.320 * cos_p, (lat_hr - lat_hr[iy_p]) * 110.574)
    r_km = np.hypot(dx_km, dy_km)

    # Pure unblended GMRT topo-mask metrics (fail loudly if GridServer fails)
    gm_mask = fetch_gmrt_grid(plo, pla, layer="topo-mask", half_deg=0.22, isotropic=True)  # +-24 km in both directions
    if gm_mask is None:
        raise RuntimeError(f"GMRT GridServer topo-mask fetch failed at ({plo:.4f}, {pla:.4f})")

    gz = gm_mask["z"].astype(np.float64)
    glon, glat = gm_mask["lon"], gm_mask["lat"]
    gdx, gdy = np.meshgrid(wrap_lon_180(glon - plo) * 111.320 * cos_p, (glat - pla) * 110.574)
    gr = np.hypot(gdx, gdy)
    core_g = gr <= 5.0
    ann_g = (gr >= max(float(row["r_base_km"]), 8.0)) & (gr <= 22.0)
    fin_g = np.isfinite(gz)
    cov_core = float(np.mean(fin_g[core_g])) if np.any(core_g) else 0.0
    cov_ann = float(np.mean(fin_g[ann_g])) if np.any(ann_g) else 0.0
    pk_pure = float(np.nanmax(gz[core_g])) if np.any(fin_g[core_g]) else np.nan
    bg_pure = float(np.nanpercentile(gz[ann_g], 35)) if np.sum(fin_g[ann_g]) >= 50 else np.nan
    bg_pure_med = float(np.nanmedian(gz[ann_g])) if np.sum(fin_g[ann_g]) >= 50 else np.nan
    h_pure = pk_pure - bg_pure if (np.isfinite(pk_pure) and np.isfinite(bg_pure)) else np.nan
    h_pure_med = pk_pure - bg_pure_med if (np.isfinite(pk_pure) and np.isfinite(bg_pure_med)) else np.nan
    gmrt_nearest_valid_km = float(np.min(gr[fin_g])) if np.any(fin_g) else np.nan
    dx_pure_m = float(gm_mask["dx_m"])

    # Volume estimate (km^3) above base_depth_m inside r <= r_base_km * 1.25
    r_vol = min(max(float(row["r_base_km"]) * 1.25, 6.0), 25.0)
    dlat_deg = abs(float(np.median(np.diff(lat_hr))))
    dlon_deg = abs(float(np.median(np.diff(lon_hr))))
    px_area = (dlat_deg * 110.574) * (dlon_deg * 111.320 * cos_p)
    excess_km = np.maximum(elev - float(row["base_depth_m"]), 0.0) / 1000.0
    vol_km3 = float(np.sum(excess_km[r_km <= r_vol]) * px_area)

    # Exact peak-point, <= 5.0 km GMRT swath polygon provenance, and exact spherical boundary distance
    peak_cruises, peak_max_yr = check_gmrt_cruises(plo, pla, swaths=swaths, radius_km=0.0)
    near_cruises, near_max_yr = check_gmrt_cruises(plo, pla, swaths=swaths, radius_km=5.0)
    near5km_min_edge = (
        0.0
        if peak_cruises
        else check_gmrt_min_edge_km(plo, pla, swaths=swaths, search_km=10.0)
    )

    # Historical GEBCO 2022/2024 vs 2026 & Y11 knoll relocation check
    hist = _fetch_hist_gebco(plo, pla, ds22=ds22, ds24=ds24, dst22=dst22, dst24=dst24)
    z22, tid22 = hist["z22"].astype(np.float64), hist["tid22"].astype(np.int16)
    z24, tid24 = hist["z24"].astype(np.float64), hist["tid24"].astype(np.int16)
    la22, lo22 = hist["la22"], hist["lo22"]
    la24, lo24 = hist["la24"], hist["lo24"]

    iy22_s = int(np.argmin(np.abs(la22 - pla)))
    ix22_s = int(np.argmin(np.abs(wrap_lon_180(lo22 - plo))))
    iy24_s = int(np.argmin(np.abs(la24 - pla)))
    ix24_s = int(np.argmin(np.abs(wrap_lon_180(lo24 - plo))))
    summit_tid_2022 = int(tid22[iy22_s, ix22_s])
    summit_tid_2024 = int(tid24[iy24_s, ix24_s])
    summit_tid_2026 = int(row["peak_tid"])

    dx22_p, dy22_p = np.meshgrid(wrap_lon_180(lo22 - plo) * 111.320 * cos_p, (la22 - pla) * 110.574)
    r22_p = np.hypot(dx22_p, dy22_p)
    m25_22 = r22_p <= 25.0
    max22_r25 = float(np.max(z22[m25_22])) if np.any(m25_22) else np.nan
    delta_22_26_r25 = float(row["peak_elev_m"]) - max22_r25 if np.isfinite(max22_r25) else np.nan
    height_2022_same_win_m = float(row["peak_2022_m"]) - float(row["base_depth_m"])

    m15_22 = r22_p <= 15.0
    if np.any(m15_22):
        iy15, ix15 = np.unravel_index(np.argmax(np.where(m15_22, z22, -1e9)), z22.shape)
        m15_lo, m15_la = float(lo22[ix15]), float(la22[iy15])
        peak22_r15_offset_km = float(great_circle_km(plo, pla, m15_lo, m15_la))
    else:
        m15_lo, m15_la, peak22_r15_offset_km = plo, pla, np.nan

    tid_hr = cut["tid_hr"]
    px_xyz = lonlat_to_xyz([plo], [pla])[0]
    _, ik = cm.y11_knoll_tree.query(px_xyz, k=1)
    kn = cm.y11_knoll.iloc[ik]
    klo, kla = float(kn["lon"]), float(kn["Latitude"])
    d_knoll = float(row["cat_dist_y11_knoll_km"])
    peak22_r15_to_knoll_km = float(great_circle_km(klo, kla, m15_lo, m15_la))

    kn_z22 = kn_z24 = kn_z26 = kn_tid11 = kn_vgg = np.nan
    if d_knoll <= 25.0:
        dxk22, dyk22 = np.meshgrid(wrap_lon_180(lo22 - klo) * 111.320 * cos_p, (la22 - kla) * 110.574)
        mk22 = np.hypot(dxk22, dyk22) <= 2.5
        dxk24, dyk24 = np.meshgrid(wrap_lon_180(lo24 - klo) * 111.320 * cos_p, (la24 - kla) * 110.574)
        mk24 = np.hypot(dxk24, dyk24) <= 2.5
        dxk26, dyk26 = np.meshgrid(wrap_lon_180(lon_hr - klo) * 111.320 * cos_p, (lat_hr - kla) * 110.574)
        mk26 = np.hypot(dxk26, dyk26) <= 2.5
        lac, loc = cut["lat_1m"], wrap_lon_180(cut["lon_1m"])
        curv = cut["curv_1m"].astype(np.float64)
        dxkc, dykc = np.meshgrid(wrap_lon_180(loc - klo) * 111.320 * cos_p, (lac - kla) * 110.574)
        mkc = np.hypot(dxkc, dykc) <= 2.5
        if np.any(mk22):
            kn_z22 = float(np.max(z22[mk22]))
        if np.any(mk24):
            kn_z24 = float(np.max(z24[mk24]))
        if np.any(mk26):
            kn_z26 = float(np.max(elev[mk26]))
            kn_tid11 = float(np.mean(tid_hr[mk26] == 11))
        if np.any(mkc):
            kn_vgg = float(np.max(curv[mkc]))

    # Relocation / history classifier evaluated uniformly for ALL candidates (including |d22| >= 200 m regardless of knoll distance)
    d22_val = float(row["delta_2022_2026_m"])
    if abs(d22_val) >= 200.0:
        if d_knoll >= 25.0:
            if np.isfinite(peak22_r15_offset_km) and peak22_r15_offset_km >= 5.0:
                knoll_reloc_class = "AMBIGUOUS_SHIFT_NO_KNOLL"
            else:
                knoll_reloc_class = "NEW_SHARPENED_NO_KNOLL"
        elif (
            np.isfinite(peak22_r15_offset_km)
            and peak22_r15_offset_km >= 5.0
            and peak22_r15_to_knoll_km <= 2.5
            and np.isfinite(kn_tid11)
            and kn_tid11 >= 0.50
            and np.isfinite(kn_z26)
            and np.isfinite(kn_z22)
            and (kn_z26 - kn_z22) <= -200.0
        ):
            knoll_reloc_class = "RELOCATED_PRE_MB_KNOLL"
        elif np.isfinite(peak22_r15_offset_km) and peak22_r15_offset_km >= 5.0:
            knoll_reloc_class = "AMBIGUOUS_UNSOUNDED_OFFSET"
        elif d_knoll <= 5.0:
            knoll_reloc_class = "Y11_KNOLL_UNDER_5KM_REVISION"
        else:
            knoll_reloc_class = "NEW_SHARPENED_SUMMIT_DISTINCT_KNOLL"
    else:
        if d_knoll >= 25.0:
            knoll_reloc_class = "NO_KNOLL_25KM"
        elif d_knoll <= 5.0:
            knoll_reloc_class = "Y11_KNOLL_UNDER_5KM_REVISION"
        else:
            knoll_reloc_class = "EXISTING_SUMMIT_PLUS_SHOULDER"

    if d_knoll >= 25.0:
        novelty_tier = "UNCATEGORIZED_6CAT"
    elif d_knoll <= 5.0:
        novelty_tier = "Y11_KNOLL_UNDER_5KM_REVISION"
    else:
        novelty_tier = "Y11_KNOLL_NEIGHBOR_OR_RELOCATED"

    # Wide-field (r <= 20 km) sector coverage (>= 50% TID=11) and nearest non-TID=11 edge distance
    az_deg = (np.degrees(np.arctan2(dx_km, dy_km)) + 360.0) % 360.0
    sec_ge50 = 0
    for b in range(12):
        m_sec = (r_km > 0.5) & (r_km <= 20.0) & (az_deg >= b * 30.0) & (az_deg < (b + 1) * 30.0)
        if np.any(m_sec) and np.mean(tid_hr[m_sec] == 11) >= 0.50:
            sec_ge50 += 1
    non11 = (tid_hr != 11) & (r_km <= 25.0)
    mb_edge_dist_km = float(np.min(r_km[non11])) if np.any(non11) else 25.0

    caveats = []
    if float(row["tid11_mb_frac"]) < 0.50:
        caveats.append("PARTIAL_MULTIBEAM_CORRIDOR")
    if cov_core <= 0.0 and sec_ge50 <= 6:
        caveats.append("NARROW_SINGLE_CORRIDOR_NO_GMRT")
    if mb_edge_dist_km < 2.0:
        caveats.append("SUMMIT_NEAR_SWATH_EDGE")
    if min(
        float(row["cat_dist_gev_km"]),
        float(row["cat_dist_kw_km"]),
        float(row["cat_dist_scufn_km"]),
        float(row["cat_dist_y20_km"]),
        float(row["cat_dist_y11_smt_km"]),
    ) < 35.0:
        caveats.append("NEAR_CATALOG_APRON_OR_CHAIN")
    if float(row["cat_dist_y11_knoll_km"]) < 25.0:
        caveats.append("Y11_SUB1KM_KNOLL_PROXIMITY")
    if float(row["vgg_summit_E"]) < 10.0 or float(row["vgg_summit_snr"]) < 2.0:
        caveats.append("WEAK_SUMMIT_VGG")
    if np.isfinite(gmrt_nearest_valid_km) and gmrt_nearest_valid_km > 0.25 and cov_core > 0.0:
        caveats.append("GMRT_SUMMIT_GAP")

    return {
        "gmrt_fetch_ok": True,
        "gmrt_mask_cov_core": cov_core,
        "gmrt_mask_cov_ann": cov_ann,
        "gmrt_nearest_valid_km": gmrt_nearest_valid_km,
        "gmrt_pure_peak_m": pk_pure,
        "gmrt_pure_bg_m": bg_pure,
        "gmrt_pure_bg_med_m": bg_pure_med,
        "gmrt_pure_height_m": h_pure,
        "gmrt_pure_height_med_m": h_pure_med,
        "gmrt_pure_dx_m": dx_pure_m,
        "vol_km3": vol_km3,
        "peak_gmrt_cruises": "; ".join(peak_cruises[:4]) if peak_cruises else "NONE",
        "peak_gmrt_max_yr": peak_max_yr,
        "near5km_gmrt_cruises": "; ".join(near_cruises[:4]) if near_cruises else "NONE",
        "near5km_gmrt_max_yr": near_max_yr,
        "near5km_gmrt_min_edge_km": near5km_min_edge,
        "summit_tid_2022": summit_tid_2022,
        "summit_tid_2024": summit_tid_2024,
        "summit_tid_2026": summit_tid_2026,
        "height_2022_same_win_m": height_2022_same_win_m,
        "delta_2022_2026_r25_m": delta_22_26_r25,
        "peak22_r15_offset_km": peak22_r15_offset_km,
        "peak22_r15_to_knoll_km": peak22_r15_to_knoll_km,
        "knoll_z22_m": kn_z22,
        "knoll_z24_m": kn_z24,
        "knoll_z26_m": kn_z26,
        "knoll_tid11_frac": kn_tid11,
        "knoll_vgg_E": kn_vgg,
        "knoll_reloc_class": knoll_reloc_class,
        "novelty_tier": novelty_tier,
        "mb_az_ann20_ge50_12": int(sec_ge50),
        "mb_edge_dist_km": mb_edge_dist_km,
        "morph_caveat": "|".join(caveats) if caveats else "NONE",
    }


def main():
    df1 = pd.read_csv(ROOT_DIR / "candidates_verified_stratified.csv")
    df2 = pd.read_csv(ROOT_DIR / "candidates_verified_recent_mb.csv")
    df_all = pd.concat([df2, df1], ignore_index=True)

    # Deduplicate at 25.0 km keeping taller height_m (then snr)
    df_all = df_all.sort_values(["height_m", "snr"], ascending=[False, False]).reset_index(drop=True)
    kept = []
    for _, r in df_all.iterrows():
        if any(great_circle_km(r["peak_lon"], r["peak_lat"], k["peak_lon"], k["peak_lat"]) < 25.0 for k in kept):
            continue
        kept.append(r)
    df_ded = pd.DataFrame(kept).reset_index(drop=True)
    print(f"Merged unique Stage 2 5-catalog candidates (25 km dedup): {len(df_ded)}")

    ds = OceanDatasets(use_opendap=True)
    cm = CatalogMatcher()
    swaths = load_gmrt_swath_index()
    ds22 = ds24 = dst22 = dst24 = None
    if any(not (HIST_CACHE_DIR / (f"hist_tid_{float(r['peak_lon']):.4f}_{float(r['peak_lat']):.4f}".replace("-", "m") + ".npz")).exists() for _, r in df_ded.iterrows()):
        ds22 = xr.open_dataset(GEBCO_2022_URL, engine="netcdf4")["elevation"]
        ds24 = xr.open_dataset(GEBCO_2024_URL, engine="netcdf4")["elevation"]
        dst22 = xr.open_dataset(GEBCO_2022_TID_URL, engine="netcdf4")["tid"]
        dst24 = xr.open_dataset(GEBCO_2024_TID_URL, engine="netcdf4")["tid"]

    audited = []
    for _, r in df_ded.iterrows():
        rd = r.to_dict()
        lo, la = float(rd["peak_lon"]), float(rd["peak_lat"])
        ns = "N" if la >= 0 else "S"
        ew = "E" if lo >= 0 else "W"
        rd["candidate_id"] = f"DS26-SMT-{abs(la):04.1f}{ns}-{abs(lo):05.1f}{ew}"
        rd.update(audit_one(r, ds, swaths, cm, ds22=ds22, ds24=ds24, dst22=dst22, dst24=dst24))
        mb_ok = (
            rd["peak_tid"] == 11
            and np.isfinite(rd["height_mb_only_m"])
            and rd["height_mb_only_m"] >= 1000.0
            and rd["mb_az_bins_12"] >= 10
            and rd["ray11_base_16"] >= 13
        )
        vgg_ok = (
            rd["vgg_peak_E"] >= 15.0
            and rd["vgg_snr"] >= 2.5
            and rd["vgg_offset_km"] <= 8.0
        )
        rd["gold_mb_enclosed"] = bool(mb_ok)
        rd["gold_vgg_aligned"] = bool(vgg_ok)
        rd["gold_tier"] = "GOLD_BOTH" if (mb_ok and vgg_ok) else "SILVER_MB_ONLY"
        if rd["gmrt_mask_cov_core"] >= 0.40 and rd["gmrt_nearest_valid_km"] <= 0.25 and rd["novelty_tier"] == "UNCATEGORIZED_6CAT":
            rd["evidence_class"] = "ROBUST_UNCATEGORIZED_GMRT"
        elif rd["gmrt_mask_cov_core"] >= 0.40 and rd["gmrt_nearest_valid_km"] <= 0.25:
            rd["evidence_class"] = "ROBUST_GMRT_REVISION_OR_SHOULDER"
        elif rd["gmrt_mask_cov_core"] <= 0.0 and (rd["vgg_offset_km"] > 8.0 or (rd["vgg_summit_snr"] < 2.0 and rd["tid11_ann_frac"] < 0.30)):
            rd["evidence_class"] = "WEAK_UNCONFIRMED_CORRIDOR"
        else:
            rd["evidence_class"] = "PLAUSIBLE_CORRIDOR_OR_FLANK"
        audited.append(rd)

    df_all_aud = pd.DataFrame(audited)
    # Stable identifier: the v1 rank used by referee round 1 (candidates_v1_input.csv = released v1 table).
    v1 = pd.read_csv(ROOT_DIR / "candidates_v1_input.csv")[["candidate_id", "rank"]].rename(columns={"rank": "v1_rank"})
    df_all_aud = df_all_aud.merge(v1, on="candidate_id", how="left")
    if df_all_aud["v1_rank"].isna().any():
        raise RuntimeError("Stage-2 candidate set differs from v1; re-rank required")
    df_all_aud = df_all_aud.sort_values("v1_rank").reset_index(drop=True)
    # v1-era labels are superseded by classify_v2.py (evidence tier, novelty class, release group); not shipped.
    df_all_aud = df_all_aud.drop(columns=V1_LABEL_COLUMNS, errors="ignore")
    df_all_aud.to_csv(ROOT_DIR / "audit_all25.csv", index=False)
    print(f"Saved audit_all25.csv ({len(df_all_aud)} rows; literature and tiering are applied in classify_v2.py)")


if __name__ == "__main__":
    main()
