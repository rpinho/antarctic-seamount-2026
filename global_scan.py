"""Channel 1: Fast Global 1-arcmin Bathymetry + VGG v34 Scan against 5 global catalogs."""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from catalog_utils import CatalogMatcher, point_in_ring

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = str(ROOT_DIR / "data_grids")


def compute_coarse_background(topo, factor=4):
    """Compute robust regional abyssal baseline on 4x-coarsened grid (~7.4 km/px) using 35th percentile."""
    ny, nx = topo.shape
    ny_c, nx_c = ny // factor, nx // factor
    blocks = topo[:ny_c * factor, :nx_c * factor].reshape(ny_c, factor, nx_c, factor)
    coarse = np.median(blocks, axis=(1, 3)).astype(np.float32)
    # Longitude is periodic: pad 3 coarse columns by wrapping (antimeridian-safe), latitude by edge replication.
    padded = np.pad(coarse, ((3, 3), (0, 0)), mode="edge")
    padded = np.pad(padded, ((0, 0), (3, 3)), mode="wrap")
    bg_coarse = ndimage.percentile_filter(padded, percentile=35, size=7, mode="nearest")[3:-3, 3:-3]
    bg_full = ndimage.zoom(bg_coarse, factor, order=1).astype(np.float32)
    return bg_full[:ny, :nx]


def quick_1m_morphology(topo, curv, lat, lon, iy, ix):
    """Fast 1-arcmin morphological screen to discard obvious continental shelves & long linear ridges."""
    la0 = float(lat[iy])
    lo0 = float(lon[ix])
    cos_p = max(np.cos(np.radians(la0)), 0.15)
    dy_px = int(np.ceil(60.0 / 1.853))
    dx_px = int(np.ceil(60.0 / (1.853 * cos_p)))
    ny, nx = topo.shape
    y0, y1 = max(0, iy - dy_px), min(ny, iy + dy_px + 1)
    xs_idx = (np.arange(ix - dx_px, ix + dx_px + 1)) % nx
    patch = topo[y0:y1, :][:, xs_idx]
    curv_p = curv[y0:y1, :][:, xs_idx]
    lat_p = lat[y0:y1]
    dx_1d = ((lon[xs_idx] - lo0 + 180.0) % 360.0) - 180.0
    dx_km, dy_km = np.meshgrid(dx_1d * 111.320 * cos_p, (lat_p - la0) * 110.574)
    r_km = np.hypot(dx_km, dy_km)

    peak = float(topo[iy, ix])
    ann = patch[(r_km >= 25.0) & (r_km <= 55.0) & (patch < -100.0)]
    if len(ann) < 40:
        return None
    q65 = float(np.percentile(ann, 65))
    med0 = float(np.median(ann))
    mad0 = float(1.4826 * np.median(np.abs(ann - med0)))
    clipped = ann[ann <= max(q65, med0) + 1.5 * max(mad0, 30.0)]
    if len(clipped) < 20:
        clipped = ann
    bg = float(np.median(clipped))
    if bg > -1400.0:
        return None
    h = peak - bg
    if h < 750.0:
        return None

    drops = []
    for th in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        ux, uy = np.cos(th), np.sin(th)
        proj = dx_km * ux + dy_km * uy
        perp = np.abs(-dx_km * uy + dy_km * ux)
        ray_mask = (proj >= 2.0) & (proj <= 32.0) & (perp <= 2.8)
        if np.any(ray_mask):
            drops.append((peak - float(np.min(patch[ray_mask]))) / h)
        else:
            drops.append(0.0)
    n_drop_55 = int(np.sum(np.array(drops) >= 0.55))
    min_drop = float(np.min(drops))
    if n_drop_55 < 6 or min_drop < 0.30:
        return None

    half_m = (patch >= bg + 0.50 * h) & (r_km <= 35.0)
    lbl, _ = ndimage.label(half_m, structure=np.ones((3, 3), dtype=int))
    cy, cx = iy - y0, dx_px
    pl = int(lbl[cy, cx])
    if pl == 0:
        return None
    comp = (lbl == pl)
    xs_c, ys_c = dx_km[comp], dy_km[comp]
    if len(xs_c) < 2:
        return None
    if len(xs_c) >= 4:
        cov = np.cov(np.vstack([xs_c, ys_c]))
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        ar = float(np.sqrt(max(ev[0], 1e-4) / max(ev[1], 0.2)))
    else:
        ar = 1.5
    if ar > 3.0:
        return None

    vgg_max = float(np.max(curv_p[r_km <= 8.0]))
    return {
        "lon": lo0, "lat": la0, "peak_1m_m": peak, "bg_1m_m": bg, "height_1m_m": h,
        "n_drop8_55": n_drop_55, "min_drop8": min_drop, "ar_1m": ar, "vgg_peak_E": vgg_max,
    }


def main():
    t0 = time.time()
    print("Loading topo_27.1.nc, curv_34.1.nc, SID_V2.7.nc...")
    ds_t = xr.open_dataset(f"{DATA_DIR}/topo_27.1.nc")
    ds_c = xr.open_dataset(f"{DATA_DIR}/curv_34.1.nc")
    ds_s = xr.open_dataset(f"{DATA_DIR}/SID_V2.7.nc")

    topo = ds_t["z"].values.astype(np.float32)
    curv = ds_c["z"].values.astype(np.float32)
    lat = ds_t["lat"].values
    lon = ds_t["lon"].values

    bg = compute_coarse_background(topo, factor=4)
    rel = topo - bg

    is_max = (ndimage.maximum_filter(topo, size=7, mode=("nearest", "wrap")) == topo)
    lat_mask = (np.abs(lat) <= 75.0)[:, None]
    cand_mask = is_max & lat_mask & (topo <= -150.0) & (bg <= -1400.0) & (rel >= 700.0)
    ys, xs = np.where(cand_mask)
    raw_peaks = int(len(ys))
    print(f"Stage 1 raw deep-ocean peaks (rel >= 700 m): {raw_peaks}")

    cand_lons = lon[xs]
    cand_lats = lat[ys]
    cand_rel = rel[ys, xs]

    cm = CatalogMatcher()
    d_gev, i_gev, d_kw, i_kw, d_sc, i_sc, d_y20, i_y20, d_y11s, i_y11s = cm.batch_min_distances(cand_lons, cand_lats)

    gev_rad = cm.gev["radius_km"].values[i_gev]
    novel_mask = (
        (d_gev >= np.maximum(20.0, 1.5 * gev_rad))
        & (d_kw >= 20.0)
        & (d_sc >= 20.0)
        & (d_y20 >= 20.0)
        & (d_y11s >= 20.0)
    )
    n_novel = int(np.sum(novel_mask))
    print(f"Uncataloged Stage 1 peaks (>= 20 km outside 5 catalogs): {n_novel}")

    poly_boxes = []
    for _, _, ring in cm.scufn_high_polygons:
        arr = np.asarray(ring, dtype=np.float64)
        if len(arr) >= 3:
            poly_boxes.append((arr[:, 0].min(), arr[:, 0].max(), arr[:, 1].min(), arr[:, 1].max(), ring))

    idx_novel = np.where(novel_mask)[0]
    idx_novel = idx_novel[np.argsort(-cand_rel[idx_novel])]

    import netCDF4 as nc4
    sid_nc = nc4.Dataset(f"{DATA_DIR}/SID_V2.7.nc")
    sid_var = sid_nc.variables["z"]
    sid_lat = ds_s["lat"].values
    sid_lon = ds_s["lon"].values

    passed = []
    for step_i, k in enumerate(idx_novel):
        if step_i % 5000 == 0:
            print(f"  Morphology screen {step_i}/{len(idx_novel)} (kept={len(passed)}, {time.time()-t0:.1f}s)...", flush=True)
        iy, ix = int(ys[k]), int(xs[k])
        lo0, la0 = float(cand_lons[k]), float(cand_lats[k])

        morph = quick_1m_morphology(topo, curv, lat, lon, iy, ix)
        if morph is None:
            continue

        in_poly = False
        for xmin, xmax, ymin, ymax, ring in poly_boxes:
            if ymin <= la0 <= ymax and ((xmin <= lo0 <= xmax) or (xmin <= lo0 + 360.0 <= xmax) or (xmin <= lo0 - 360.0 <= xmax)):
                if point_in_ring(lo0, la0, ring):
                    in_poly = True
                    break
        if in_poly:
            continue

        sy = int(np.argmin(np.abs(sid_lat - la0)))
        dlon_sid = np.abs(((sid_lon - lo0 + 180.0) % 360.0) - 180.0)
        sx = int(np.argmin(dlon_sid))
        xs_s = (np.arange(sx - 20, sx + 21)) % len(sid_lon)
        s_patch = np.asarray(sid_var[max(0, sy - 20):sy + 21, :])[:, xs_s]
        sid_frac = float(np.mean(s_patch > 0))

        morph.update({
            "dist_gev_km": float(d_gev[k]),
            "gev_name": str(cm.gev["name"].iloc[i_gev[k]]),
            "dist_kw_km": float(d_kw[k]),
            "kw_id": str(cm.kw["id"].iloc[i_kw[k]]),
            "dist_scufn_km": float(d_sc[k]),
            "scufn_type": str(cm.scufn_high_df["type"].iloc[i_sc[k]]),
            "dist_y20_km": float(d_y20[k]),
            "dist_y11s_km": float(d_y11s[k]),
            "sid_15s_frac": sid_frac,
        })
        passed.append(morph)

    df = pd.DataFrame(passed)
    if len(df):
        df = df.sort_values("height_1m_m", ascending=False).reset_index(drop=True)
    df.to_csv(ROOT_DIR / "stage1_global_candidates.csv", index=False)
    sum_path = ROOT_DIR / "stage1_summary.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    summary.update({
        "ch1_raw_peaks": raw_peaks,
        "ch1_uncataloged_5cat_peaks": n_novel,
        "ch1_morph_survivors": int(len(df)),
    })
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Stage 1 morphology survivors saved: {len(df)} candidates in {time.time()-t0:.1f}s total.")


if __name__ == "__main__":
    main()
