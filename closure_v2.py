"""Closed-contour relief and knoll-on-edifice tests for the 25 candidates (added in release v2; revised in round 4).

For each candidate (summit = audit_all25.csv peak_lon/peak_lat):

1. Closed-contour relief (edifice scale). The summit's relief above the spill level: the highest level h at which the
   summit's connected (8-neighbour) {z >= h} region either reaches a cell next to the r = CLOSURE_RMAX_KM boundary or
   a no-data cell (it "opens"), or contains a cell higher than the summit (it merges with a taller parent). The level is
   computed exactly by a priority flood from the summit (no contour stepping, so no rounding up). The closing region must
   lie within r <= CLOSURE_RMAX_KM = 15 km of the summit, so a summit does not gain relief from a wider massif or ridge.
     - closed_relief_all_m   : GEBCO 2026, every cell
     - closed_relief_tid11_m : GEBCO 2026, only TID = 11 (multibeam) cells; all other cells are treated as no data
     - closed_relief_2022_m  : GEBCO 2022, every cell
     - closed_relief_all_r40_m: GEBCO 2026, every cell, boundary at r = 40 km (the round-2/3 definition, for reference)
     - closed_relief_gmrt_fill{0,025,05}_m: GMRT GridServer topo-mask (only cells with ship soundings or contributed
       grids), isotropic r <= 26 km window, at full GMRT resolution (no decimation). Unsounded holes up to 0 / 0.25 /
       0.5 km from a sounding are first filled with the nearest sounding. With fill 0 every unsounded cell, including a
       single dropped beam, opens the region. closed_how_* says whether the region opened at the
       r = 15 km boundary ("boundary"), at an unsounded cell ("nodata") or merged with a higher summit ("parent").
       closed_relief_gmrt_fill_m = the GMRT_GAP_FILL_KM value used for the ROBUST tier.
   gmrt_summit_to_gap_km = distance from the GMRT summit (full resolution) to the nearest unsounded GMRT cell.
   mb_closed_relief_m = max(tid11, GMRT fill 0).

2. Knoll-on-edifice test, for EVERY Yesson et al. (2011) knoll (any height) within 25 km of the summit. Locate the knoll
   at the highest GEBCO cell within KNOLL_LOCATE_KM of its catalog position (the catalog positions are rounded and were
   picked on older grids), then climb by steepest ascent to a local maximum M. The older variant, climbing from the single
   nearest cell, is reported too (columns *_nearestcell) as a sensitivity check. If M is within 1 km of the candidate summit, the knoll sits
   on the candidate's own edifice (relief 0). Otherwise compute exactly the saddle between M and the summit (minimax
   path, r <= 40 km) and M's relief above it. A knoll whose local maximum rises < KNOLL_SEPARATE_RELIEF_M above that
   saddle is not a separate feature: it is this edifice. knoll_min_relief_{2026,2022}_m = the smallest such relief over
   all knolls within 25 km; knolls_25km lists every knoll as distance:relief2026/relief2022 (nearest-cell variant in
   brackets). The knoll_* columns without "min" describe the nearest knoll. Done on GEBCO 2026 and GEBCO 2022.
   knoll_on_edifice_any = a knoll is on this edifice in GEBCO 2026 or in GEBCO 2022 (used for the novelty class: the
   catalog was built from older grids, so an entry that is this edifice in either grid counts).

Inputs are cut out from CEDA OPeNDAP (GEBCO) and GMRT GridServer and cached in data_cache/closure_v2/;
`--offline` reads only the cache. Every fetch failure raises: nothing is silently treated as zero coverage.
Output: closure_v2.csv
"""

import argparse
import heapq
import os
import time
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import requests
from scipy import ndimage

from catalog_utils import _read_pangaea_tsv, great_circle_km

ROOT_DIR = Path(__file__).resolve().parent
CACHE = ROOT_DIR / "data_cache" / "closure_v2"
URLS = {
    "2026": ("https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2026/sub_ice_topography_bathymetry/netcdf/GEBCO_2026_sub_ice.nc",
             "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2026/type_identifier_grid/netcdf/gebco_2026_tid.nc"),
    "2022": ("https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2022/sub_ice_topography_bathymetry/netcdf/GEBCO_2022_sub_ice_topo.nc",
             "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2022/type_identifier_grid/netcdf/GEBCO_2022_TID.nc"),
}
HALF_KM = 66.0
GMRT_HALF_KM = 26.0
RMAX_KM = 40.0           # saddle search radius for the knoll test, and the reference (round 2/3) closure boundary
CLOSURE_RMAX_KM = 15.0   # edifice-scale closure boundary
GMRT_FILL_KMS = (0.0, 0.25, 0.5)
KNOLL_SEARCH_KM = 25.0
KNOLL_SEPARATE_RELIEF_M = 100.0
SUMMIT_MATCH_KM = 1.0
KNOLL_LOCATE_KM = 1.5    # knoll located at the highest cell within this of its catalog position
GMRT_GAP_FILL_KM = 0.25  # fill radius of the sounding-only closure used for the ROBUST tier (0.5 km reported too)


def wrap(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def local_r(lon, lat, lo0, la0):
    c = np.cos(np.radians(la0))
    X, Y = np.meshgrid(wrap(lon - lo0) * 111.32 * c, (lat - la0) * 110.574)
    return np.hypot(X, Y)


def fetch_gebco(year, k, lo, la, offline):
    f = CACHE / f"gebco{year}_{k:02d}.npz"
    if f.exists():
        return dict(np.load(f))
    if offline:
        raise RuntimeError(f"--offline but {f} is missing")
    ue, ut = URLS[year]
    de, dt = netCDF4.Dataset(ue), netCDF4.Dataset(ut)
    vz = [v for v in de.variables if v not in ("lat", "lon", "crs")][0]
    vt = [v for v in dt.variables if v not in ("lat", "lon", "crs")][0]
    lat, lon = de.variables["lat"][:].data, de.variables["lon"][:].data
    dlat, dlon = HALF_KM / 110.574, HALF_KM / (111.32 * np.cos(np.radians(la)))
    i0, i1 = int(np.searchsorted(lat, la - dlat)), int(np.searchsorted(lat, la + dlat))
    j0, j1 = int(np.searchsorted(lon, lo - dlon)), int(np.searchsorted(lon, lo + dlon))
    if not (0 <= j0 < j1 <= len(lon)):
        raise RuntimeError(f"#{k}: window crosses the antimeridian; not supported for these 25 candidates")
    for att in range(4):
        try:
            z = np.asarray(de.variables[vz][i0:i1, j0:j1], dtype=np.float32)
            t = np.asarray(dt.variables[vt][i0:i1, j0:j1], dtype=np.int16)
            break
        except Exception as e:  # noqa: BLE001 - retried, then re-raised
            if att == 3:
                raise
            print("retry", year, k, e, flush=True)
            time.sleep(10)
    out = {"z": z, "tid": t, "lat": lat[i0:i1], "lon": lon[j0:j1]}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def fetch_gmrt(k, lo, la, offline):
    f = CACHE / f"gmrt_iso26_{k:02d}.nc"
    if not (f.exists() and f.stat().st_size > 500):
        if offline:
            raise RuntimeError(f"--offline but {f} is missing")
        hlat, hlon = GMRT_HALF_KM / 110.574, GMRT_HALF_KM / (111.32 * np.cos(np.radians(la)))
        p = {"north": la + hlat, "south": la - hlat, "east": lo + hlon, "west": lo - hlon,
             "layer": "topo-mask", "format": "netcdf", "resolution": "high"}
        for att in range(3):
            r = requests.get("https://www.gmrt.org/services/GridServer", params=p, timeout=180)
            if r.ok and len(r.content) > 500:
                CACHE.mkdir(parents=True, exist_ok=True)
                f.write_bytes(r.content)
                break
            if att == 2:
                raise RuntimeError(f"#{k}: GMRT GridServer failed (HTTP {r.status_code})")
            time.sleep(5)
    d = netCDF4.Dataset(f)
    nx, ny = [int(v) for v in d["dimension"][:]]
    xr_, yr_ = d["x_range"][:], d["y_range"][:]
    z = np.asarray(d["z"][:], dtype=np.float64).reshape(ny, nx)[::-1, :]
    return np.linspace(xr_[0], xr_[1], nx), np.linspace(yr_[0], yr_[1], ny), z


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _flood(z, ok, start, stop):
    """Priority flood (highest cell first) from `start` over cells where `ok`. Returns (level, cell) for the first
    popped cell with stop(cell) true, where level = the lowest elevation on the best path so far (exact spill level)."""
    ny, nx = z.shape
    seen = np.zeros(z.shape, bool)
    seen[start] = True
    heap = [(-z[start], start)]
    level = z[start]
    while heap:
        nz, c = heapq.heappop(heap)
        level = min(level, -nz)
        if stop(c):
            return float(level), c
        y, x = c
        for dy, dx in _NB:
            v = (y + dy, x + dx)
            if 0 <= v[0] < ny and 0 <= v[1] < nx and ok[v] and not seen[v]:
                seen[v] = True
                heapq.heappush(heap, (-z[v], v))
    return np.nan, None


def closed_relief(z, r, iy, ix, rmax=CLOSURE_RMAX_KM):
    """Exact relief of summit (iy, ix) above its spill level within r <= rmax; returns (relief_m, how)."""
    ok = np.isfinite(z) & (r <= rmax)
    nodata = ~np.isfinite(z)
    pad = np.pad(~ok, 1, constant_values=True)
    nb_bad = ndimage.binary_dilation(pad, structure=np.ones((3, 3)))[1:-1, 1:-1]
    nb_nodata = ndimage.binary_dilation(np.pad(nodata, 1, constant_values=False), structure=np.ones((3, 3)))[1:-1, 1:-1]
    top = z[iy, ix]
    level, c = _flood(z, ok, (iy, ix), lambda c: nb_bad[c] or z[c] > top + 0.5)
    if c is None:
        return np.nan, "none"
    how = "parent" if z[c] > top + 0.5 else ("nodata" if nb_nodata[c] else "boundary")
    return float(top - level), how


def dist_to_gap(finite, iy, ix, cell_km):
    """Distance (km) from cell (iy, ix) to the nearest unsounded cell in the window (inf if fully sounded)."""
    gy, gx = np.nonzero(~finite)
    if len(gy) == 0:
        return np.inf
    return float(np.min(np.hypot(gy - iy, gx - ix)) * cell_km)


def climb(z, iy, ix):
    ny, nx = z.shape
    while True:
        y0, y1, x0, x1 = max(iy - 1, 0), min(iy + 2, ny), max(ix - 1, 0), min(ix + 2, nx)
        w = z[y0:y1, x0:x1]
        jy, jx = np.unravel_index(np.argmax(w), w.shape)
        ny_, nx_ = y0 + jy, x0 + jx
        if w[jy, jx] <= z[iy, ix]:
            return iy, ix
        iy, ix = ny_, nx_


def saddle_relief(z, r, m, s):
    """Exact relief of local max m above the saddle joining it to summit s (both (iy, ix)), within r <= RMAX_KM."""
    if m == s:
        return 0.0
    ok = np.isfinite(z) & (r <= RMAX_KM)
    level, c = _flood(z, ok, m, lambda c: c == s)
    return float(z[m] - level) if c is not None else np.nan


def knoll_test(g, lo_s, la_s, klo, kla, locate_km=KNOLL_LOCATE_KM):
    z = g["z"].astype(float)
    r = local_r(g["lon"], g["lat"], lo_s, la_s)
    s = np.unravel_index(np.argmax(np.where(r <= 6, z, -1e9)), z.shape)
    if locate_km > 0:
        rk = local_r(g["lon"], g["lat"], klo, kla)
        ky, kx = np.unravel_index(np.argmax(np.where(rk <= locate_km, z, -1e9)), z.shape)
    else:
        ky = int(np.argmin(np.abs(g["lat"] - kla)))
        kx = int(np.argmin(np.abs(wrap(g["lon"] - klo))))
    m = climb(z, int(ky), int(kx))
    m_to_s = great_circle_km(float(g["lon"][m[1]]), float(g["lat"][m[0]]), float(g["lon"][s[1]]), float(g["lat"][s[0]]))
    if m_to_s <= SUMMIT_MATCH_KM:
        m = s
    return float(m_to_s), saddle_relief(z, r, m, s)


def compute(offline=False, aud=None):
    """Return the closure table for the candidates in `aud` (default audit_all25.csv)."""
    if aud is None:
        aud = pd.read_csv(ROOT_DIR / "audit_all25.csv")
    aud = aud.sort_values("v1_rank")
    kn = _read_pangaea_tsv(ROOT_DIR / "data_catalogs" / "yesson" / "yesson2011_knolls.tsv")
    kn["lon"] = wrap(kn["Longitude"])
    rows = []
    for _, c in aud.iterrows():
        k, lo, la = int(c.v1_rank), float(c.peak_lon), float(c.peak_lat)
        g26 = fetch_gebco("2026", k, lo, la, offline)
        g22 = fetch_gebco("2022", k, lo, la, offline)
        o = {"v1_rank": k}
        z = g26["z"].astype(float)
        r = local_r(g26["lon"], g26["lat"], lo, la)
        iy, ix = np.unravel_index(np.argmax(np.where(r <= 6, z, -1e9)), z.shape)
        slo, sla = float(g26["lon"][ix]), float(g26["lat"][iy])
        r = local_r(g26["lon"], g26["lat"], slo, sla)
        o["closed_relief_all_m"], o["closed_how_all"] = closed_relief(z, r, iy, ix)
        o["closed_relief_all_r40_m"], _ = closed_relief(z, r, iy, ix, rmax=RMAX_KM)
        zmb = np.where(g26["tid"] == 11, z, np.nan)
        o["closed_relief_tid11_m"], o["closed_how_tid11"] = closed_relief(zmb, r, iy, ix)
        z22 = g22["z"].astype(float)
        r22 = local_r(g22["lon"], g22["lat"], slo, sla)
        j = np.unravel_index(np.argmax(np.where(r22 <= 6, z22, -1e9)), z22.shape)
        o["closed_relief_2022_m"], _ = closed_relief(z22, r22, *j)
        o["z2022_max_r6_m"] = float(z22[j])
        glon, glat, gz = fetch_gmrt(k, lo, la, offline)
        rg = local_r(glon, glat, slo, sla)
        if np.isfinite(gz[rg <= 5]).any():
            cell_km = float(np.sqrt(abs(np.median(np.diff(glon)) * 111.32 * np.cos(np.radians(sla)) * np.median(np.diff(glat)) * 110.574)))
            dist, (fy, fx) = ndimage.distance_transform_edt(~np.isfinite(gz), return_indices=True)
            for fk in GMRT_FILL_KMS:
                gf = gz[fy, fx]
                gf[dist * cell_km > fk + 1e-9] = np.nan   # fk = 0 keeps soundings only
                jy, jx = np.unravel_index(np.argmax(np.where((rg <= 5) & np.isfinite(gf), gf, -1e9)), gf.shape)
                tag = {0.0: "0", 0.25: "025", 0.5: "05"}[fk]
                o[f"closed_relief_gmrt_fill{tag}_m"], o[f"closed_how_gmrt_fill{tag}"] = closed_relief(gf, rg, jy, jx)  # full resolution
            iy0, ix0 = np.unravel_index(np.argmax(np.where((rg <= 5) & np.isfinite(gz), gz, -1e9)), gz.shape)
            o["gmrt_summit_to_gap_km"] = float(dist_to_gap(np.isfinite(gz), iy0, ix0, cell_km))
            o["gmrt_cell_km"] = cell_km
        else:
            for tag in ("0", "025", "05"):
                o[f"closed_relief_gmrt_fill{tag}_m"], o[f"closed_how_gmrt_fill{tag}"] = np.nan, "no GMRT data within 5 km"
            o["gmrt_summit_to_gap_km"] = np.nan
            o["gmrt_cell_km"] = np.nan
        ftag = {0.0: "0", 0.25: "025", 0.5: "05"}[GMRT_GAP_FILL_KM]
        o["closed_relief_gmrt_m"] = o["closed_relief_gmrt_fill0_m"]
        o["closed_relief_gmrt_fill_m"] = o[f"closed_relief_gmrt_fill{ftag}_m"]
        o["mb_closed_relief_m"] = float(np.nanmax([o["closed_relief_tid11_m"], o["closed_relief_gmrt_m"]]))
        d = great_circle_km(kn["lon"].values, kn["Latitude"].values, slo, sla)
        i = int(np.argmin(d))
        o["knoll_lon"], o["knoll_lat"] = float(kn["lon"].iloc[i]), float(kn["Latitude"].iloc[i])
        o["knoll_dist_km"], o["knoll_height_m"] = float(d[i]), float(kn["Height [m]"].iloc[i])
        o["knoll_elev_m"] = float(kn["Elevation [m a.s.l.]"].iloc[i])
        near = np.argsort(d)
        near = [int(j) for j in near if d[j] <= KNOLL_SEARCH_KM]
        o["n_knolls_25km"] = len(near)
        det, rel26, rel22, a26, a22 = [], [], [], [], []
        for j in near:
            kj = (float(kn["lon"].iloc[j]), float(kn["Latitude"].iloc[j]))
            m26, r26 = knoll_test(g26, slo, sla, *kj)
            m22, r22_ = knoll_test(g22, slo, sla, *kj)
            a26.append(knoll_test(g26, slo, sla, *kj, locate_km=0)[1])
            a22.append(knoll_test(g22, slo, sla, *kj, locate_km=0)[1])
            if j == i:
                o["knoll_max_to_summit_km_2026"], o["knoll_relief_above_saddle_2026_m"] = m26, r26
                o["knoll_max_to_summit_km_2022"], o["knoll_relief_above_saddle_2022_m"] = m22, r22_
            rel26.append(r26)
            rel22.append(r22_)
            det.append(f"{d[j]:.1f}:{r26:.0f}/{r22_:.0f} [{a26[-1]:.0f}/{a22[-1]:.0f}]")
        o["knolls_25km"] = "; ".join(det)
        o["knoll_min_relief_2026_m"] = float(np.nanmin(rel26)) if near else np.nan
        o["knoll_min_relief_2022_m"] = float(np.nanmin(rel22)) if near else np.nan
        o["knoll_on_edifice"] = bool(near) and o["knoll_min_relief_2026_m"] < KNOLL_SEPARATE_RELIEF_M
        o["knoll_on_edifice_2022"] = bool(near) and o["knoll_min_relief_2022_m"] < KNOLL_SEPARATE_RELIEF_M
        o["knoll_any_near_threshold"] = bool(near) and bool(np.any(
            np.abs(np.r_[rel26, rel22] - KNOLL_SEPARATE_RELIEF_M) <= 50.0))
        o["knoll_on_edifice_any"] = o["knoll_on_edifice"] or o["knoll_on_edifice_2022"]
        o["knoll_min_relief_2026_nearestcell_m"] = float(np.nanmin(a26)) if near else np.nan
        o["knoll_min_relief_2022_nearestcell_m"] = float(np.nanmin(a22)) if near else np.nan
        on_any_a = bool(near) and min(o["knoll_min_relief_2026_nearestcell_m"], o["knoll_min_relief_2022_nearestcell_m"]) < KNOLL_SEPARATE_RELIEF_M
        o["knoll_localization_sensitive"] = bool(near) and (on_any_a != o["knoll_on_edifice_any"])
        rows.append(o)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    df = compute(a.offline)
    df.to_csv(ROOT_DIR / "closure_v2.csv", index=False)
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
