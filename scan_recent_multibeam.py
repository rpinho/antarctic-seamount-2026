"""Channel 2: 15-arcsec (~450 m) GEBCO 2026 direct scan along 2024-2026 GMRT multibeam swath tiles."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import shapefile
import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from catalog_utils import CatalogMatcher, point_in_ring
from analyzer import GEBCO_2026_ELEV_URL, GEBCO_2026_TID_URL, DATA_DIR, slice_lon_wrapped, wrap_lon_180

ROOT_DIR = Path(__file__).resolve().parent


def get_recent_swath_tiles(min_year=2024, tile_deg=2.0):
    sf = shapefile.Reader(str(ROOT_DIR / "data_catalogs/gmrt_swaths/gmrt_swath_polygons.shp"))
    tiles = {}
    for idx in range(len(sf)):
        rec = sf.record(idx).as_dict()
        yr = rec.get("YEAR", 0)
        start = str(rec.get("START", ""))
        if not (yr >= min_year or start >= str(min_year)):
            continue
        shp = sf.shape(idx)
        pts = np.asarray(shp.points)
        if len(pts) == 0:
            continue
        lons = wrap_lon_180(pts[:, 0])
        lats = pts[:, 1]
        for lo, la in zip(lons, lats):
            if abs(la) > 75.0:
                continue
            t_lo = int(np.floor(lo / tile_deg)) * tile_deg
            t_la = int(np.floor(la / tile_deg)) * tile_deg
            key = (float(t_lo), float(t_la))
            tiles.setdefault(key, set()).add(f"{rec['CRUISE']}({rec['VESSEL']},{start[:4]})")
    return tiles


def _scan_tile_chunk(args):
    chunk_tiles, tile_cruises, tile_deg = args
    cm = CatalogMatcher()
    ds_e = xr.open_dataset(GEBCO_2026_ELEV_URL, engine="netcdf4")["elevation"]
    ds_t = xr.open_dataset(GEBCO_2026_TID_URL, engine="netcdf4")["tid"]
    candidates = []
    n_raw_peaks = 0
    failed_tiles = []
    pad = 0.25
    for t_lo, t_la in chunk_tiles:
        lat_lo = max(-78.0, t_la - pad)
        lat_hi = min(78.0, t_la + tile_deg + pad)
        lon_lo = t_lo - pad
        lon_hi = t_lo + tile_deg + pad
        try:
            elev = slice_lon_wrapped(ds_e.sel(lat=slice(lat_lo, lat_hi)), lon_lo, lon_hi).load()
            tid = slice_lon_wrapped(ds_t.sel(lat=slice(lat_lo, lat_hi)), lon_lo, lon_hi).load()
        except Exception:
            try:  # one retry; a tile that still fails is reported, never silently treated as empty
                elev = slice_lon_wrapped(ds_e.sel(lat=slice(lat_lo, lat_hi)), lon_lo, lon_hi).load()
                tid = slice_lon_wrapped(ds_t.sel(lat=slice(lat_lo, lat_hi)), lon_lo, lon_hi).load()
            except Exception:
                failed_tiles.append((t_lo, t_la))
                continue

        e_arr = elev.values.astype(np.float32)
        t_arr = tid.values
        if np.sum((t_arr == 11) & (e_arr < -1500.0)) < 50:
            continue

        lats = elev.coords["lat"].values
        lons = elev.coords["lon"].values
        ny, nx = e_arr.shape
        if ny < 40 or nx < 40:
            continue
        bg = ndimage.percentile_filter(e_arr[::4, ::4], percentile=30, size=11)
        bg_full = ndimage.zoom(bg, (ny / bg.shape[0], nx / bg.shape[1]), order=1)
        rel = e_arr - bg_full

        is_max = (ndimage.maximum_filter(e_arr, size=15) == e_arr)
        lons_w = wrap_lon_180(lons)
        in_core = (lats[:, None] >= t_la) & (lats[:, None] < t_la + tile_deg) & (lons_w[None, :] >= t_lo) & (lons_w[None, :] < t_lo + tile_deg)
        mask = is_max & in_core & (t_arr == 11) & (e_arr <= -150.0) & (bg_full <= -1400.0) & (rel >= 700.0)
        ys, xs = np.where(mask)
        n_raw_peaks += int(len(ys))
        if len(ys) == 0:
            continue

        c_lons = lons_w[xs]
        c_lats = lats[ys]
        d_gev, i_gev, d_kw, _, d_sc, _, d_y20, _, d_y11s, _ = cm.batch_min_distances(c_lons, c_lats)
        gev_rad = cm.gev["radius_km"].values[i_gev]
        novel = (
            (d_gev >= np.maximum(18.0, 1.4 * gev_rad))
            & (d_kw >= 18.0)
            & (d_sc >= 18.0)
            & (d_y20 >= 18.0)
            & (d_y11s >= 18.0)
        )
        for k in np.where(novel)[0]:
            lo0, la0 = float(c_lons[k]), float(c_lats[k])
            in_poly = False
            for _, _, ring in cm.scufn_high_polygons:
                xs_r = ((np.asarray([p[0] for p in ring]) - lo0 + 180.0) % 360.0) - 180.0
                ys_r = np.asarray([p[1] for p in ring]) - la0
                if xs_r.min() <= 0 <= xs_r.max() and ys_r.min() <= 0 <= ys_r.max():
                    if point_in_ring(lo0, la0, ring):
                        in_poly = True
                        break
            if in_poly:
                continue
            candidates.append({
                "lon": lo0,
                "lat": la0,
                "peak_elev_m": float(e_arr[ys[k], xs[k]]),
                "coarse_bg_m": float(bg_full[ys[k], xs[k]]),
                "coarse_rel_m": float(rel[ys[k], xs[k]]),
                "dist_gev_km": float(d_gev[k]),
                "dist_kw_km": float(d_kw[k]),
                "dist_scufn_km": float(d_sc[k]),
                "dist_y20_km": float(d_y20[k]),
                "dist_y11s_km": float(d_y11s[k]),
                "cruises": "; ".join(sorted(tile_cruises[(t_lo, t_la)])[:3]),
            })
    return candidates, n_raw_peaks, failed_tiles


def main():
    t0 = time.time()
    tile_deg = 2.0
    tiles = get_recent_swath_tiles(min_year=2024, tile_deg=tile_deg)
    ds_topo = xr.open_dataset(f"{DATA_DIR}/topo_27.1.nc")["z"]

    deep_tiles = []
    for (t_lo, t_la) in sorted(tiles.keys()):
        sub_t = ds_topo.sel(lat=slice(t_la, t_la + tile_deg), lon=slice(t_lo, t_lo + tile_deg)).values
        if sub_t.size > 0 and float(np.min(sub_t)) <= -1500.0:
            deep_tiles.append((t_lo, t_la))
    print(f"2024-2026 GMRT {tile_deg:.0f}x{tile_deg:.0f} deg tiles: {len(tiles)} total -> {len(deep_tiles)} deep-ocean tiles.")

    n_workers = 6
    chunks = [deep_tiles[i::n_workers] for i in range(n_workers)]
    args_list = [(ch, {k: tiles[k] for k in ch}, tile_deg) for ch in chunks if ch]
    candidates = []
    total_raw_peaks = 0
    total_failed_tiles = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, fut in enumerate(as_completed([ex.submit(_scan_tile_chunk, a) for a in args_list])):
            res, nr, nf = fut.result()
            candidates.extend(res)
            total_raw_peaks += nr
            total_failed_tiles.extend(nf)
            print(f"  Worker chunk {idx + 1}/{len(args_list)} finished (+{len(res)} catalog-prefiltered candidates, raw={nr}, failed_tiles={len(nf)}, {time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(candidates)
    if len(df):
        df = df.sort_values(["coarse_rel_m", "lon", "lat"], ascending=[False, True, True]).reset_index(drop=True)
    df.to_csv(ROOT_DIR / "stage1_recent_mb_candidates.csv", index=False)
    import json
    sum_path = ROOT_DIR / "stage1_summary.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    summary.update({
        "ch2_tiles_total": int(len(tiles)),
        "ch2_tiles_deep": int(len(deep_tiles)),
        "ch2_tiles_failed": int(len(total_failed_tiles)),
        "ch2_tiles_failed_list": [list(t) for t in total_failed_tiles],
        "ch2_raw_peaks": int(total_raw_peaks),
        "ch2_catalog_prefiltered_peaks": int(len(df)),
    })
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Finished 2024-2026 multibeam scan in {time.time()-t0:.1f}s -> {total_raw_peaks} raw peaks, {len(df)} catalog-prefiltered peaks (failed_tiles={len(total_failed_tiles)})!")


if __name__ == "__main__":
    main()
