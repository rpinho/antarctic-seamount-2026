"""Shared Stage 2/3 helpers: deduplication, GMRT swath/topo-mask queries, and same-window GEBCO temporal checks."""

from pathlib import Path
import os
import requests
import time
import shapefile
import numpy as np
import pandas as pd
import xarray as xr
from analyzer import slice_lon_wrapped, wrap_lon_180
from catalog_utils import exact_min_rings_edge_km, great_circle_km, point_in_ring

ROOT_DIR = Path(__file__).resolve().parent
GEBCO_2022_URL = "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2022/sub_ice_topography_bathymetry/netcdf/GEBCO_2022_sub_ice_topo.nc"
GEBCO_2022_TID_URL = "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2022/type_identifier_grid/netcdf/GEBCO_2022_TID.nc"
GEBCO_2024_URL = "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2024/sub_ice_topography_bathymetry/netcdf/GEBCO_2024_sub_ice_topo.nc"
GEBCO_2024_TID_URL = "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2024/type_identifier_grid/netcdf/GEBCO_2024_TID.nc"
GMRT_CACHE_DIR = str(ROOT_DIR / "data_cache/gmrt")
GMRT_MASK_DIR = str(ROOT_DIR / "data_cache/gmrt_mask")


def deduplicate_seeds(df, radius_km=15.0):
    if len(df) == 0:
        return df
    df = df.sort_values("score_seed", ascending=False).reset_index(drop=True)
    kept = []
    for _, row in df.iterrows():
        lo, la = float(row["lon"]), float(row["lat"])
        if any(great_circle_km(lo, la, float(k["lon"]), float(k["lat"])) < radius_km for k in kept):
            continue
        kept.append(row)
    return pd.DataFrame(kept).reset_index(drop=True)


# cruise DOIs missing from GMRT's swath shapefile, taken from R2R (rvdata.us cruise pages)
R2R_DOI_SUPPLEMENT = {"MGL2406": "10.7284/910562"}


def load_gmrt_swath_index():
    sf = shapefile.Reader(str(ROOT_DIR / "data_catalogs/gmrt_swaths/gmrt_swath_polygons.shp"))
    swaths = []
    for i in range(len(sf)):
        shp = sf.shape(i)
        rec = sf.record(i).as_dict()
        parts = list(shp.parts) + [len(shp.points)]
        rings = [shp.points[parts[p]:parts[p + 1]] for p in range(len(parts) - 1) if parts[p + 1] - parts[p] >= 3]
        yr_s = str(rec.get("START", "0000"))[:4]
        yr = max(int(rec.get("YEAR") or 0), int(yr_s) if yr_s.isdigit() else 0)
        doi = rec.get("CRUISE_DOI", "") or R2R_DOI_SUPPLEMENT.get(rec["CRUISE"], "")
        swaths.append((shp.bbox, rings, rec["CRUISE"], rec["VESSEL"], str(rec.get("START", ""))[:10], yr, doi))
    return swaths


def _point_in_poly_rings(lon, lat, rings):
    """Even-odd parity point-in-polygon supporting shapefile holes (CCW interior rings)."""
    return (sum(1 for rg in rings if point_in_ring(lon, lat, rg)) % 2) == 1


def check_gmrt_cruises(lon, lat, swaths=None, radius_km=0.0):
    if swaths is None:
        swaths = load_gmrt_swath_index()
    lon = float(wrap_lon_180(lon))
    cos_p = max(np.cos(np.radians(lat)), 0.15)
    dlat_b = radius_km / 110.574
    dlon_b = radius_km / (111.320 * cos_p)
    hits = []
    for bbox, rings, cr, ves, st, yr, doi in swaths:
        if not (bbox[1] - dlat_b - 0.02 <= lat <= bbox[3] + dlat_b + 0.02):
            continue
        if not (
            (bbox[0] - dlon_b - 0.02 <= lon <= bbox[2] + dlon_b + 0.02)
            or (bbox[0] - dlon_b - 0.02 <= lon + 360.0 <= bbox[2] + dlon_b + 0.02)
        ):
            continue
        matched = False
        if radius_km <= 0.0:
            matched = _point_in_poly_rings(lon, lat, rings)
        else:
            if _point_in_poly_rings(lon, lat, rings):
                matched = True
            else:
                for ang in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                    qlon = lon + (radius_km * np.cos(ang)) / (111.320 * cos_p)
                    qlat = lat + (radius_km * np.sin(ang)) / 110.574
                    if _point_in_poly_rings(qlon, qlat, rings):
                        matched = True
                        break
        if matched:
            hits.append((yr, f"{cr} ({ves}, {st}, DOI:{doi})"))
    hits = sorted(set(hits), key=lambda x: (-x[0], x[1]))  # newest first; ties by name (deterministic)
    return [h[1] for h in hits], (hits[0][0] if hits else 0)


def check_gmrt_min_edge_km(lon, lat, swaths=None, search_km=10.0):
    """Exact spherical minimum boundary distance (km) to any GMRT swath polygon near (lon, lat)."""
    if swaths is None:
        swaths = load_gmrt_swath_index()
    lon = float(wrap_lon_180(lon))
    cos_p = max(np.cos(np.radians(lat)), 0.15)
    dlat_b = search_km / 110.574
    dlon_b = search_km / (111.320 * cos_p)
    best = float("inf")
    for bbox, rings, *_ in swaths:
        if not (bbox[1] - dlat_b - 0.02 <= lat <= bbox[3] + dlat_b + 0.02):
            continue
        if not (
            (bbox[0] - dlon_b - 0.02 <= lon <= bbox[2] + dlon_b + 0.02)
            or (bbox[0] - dlon_b - 0.02 <= lon + 360.0 <= bbox[2] + dlon_b + 0.02)
        ):
            continue
        d = exact_min_rings_edge_km(lon, lat, rings)
        if d < best:
            best = d
    return float(best) if np.isfinite(best) else np.nan


def fetch_gmrt_grid(lon, lat, layer="topo", half_deg=0.22, isotropic=False):
    """GMRT GridServer cutout. half_deg is the latitude half-width; with isotropic=True the longitude half-width is
    half_deg / cos(lat), so the window spans the same distance east-west as north-south (release-v2 audit)."""
    lon_half = half_deg / max(np.cos(np.radians(lat)), 0.15) if isotropic else half_deg
    key = f"{lon:.4f}_{lat:.4f}".replace("-", "m") + ("_iso" if isotropic else "")
    if layer == "topo-mask":
        nc_path = f"{GMRT_MASK_DIR}/mask_{key}.nc"
    else:
        nc_path = f"{GMRT_CACHE_DIR}/gmrt_{key}.nc"
    if not os.path.exists(nc_path):
        params = {
            "north": min(84.0, lat + half_deg),
            "south": max(-84.0, lat - half_deg),
            "east": lon + lon_half,
            "west": lon - lon_half,
            "layer": layer,
            "format": "netcdf",
            "resolution": "high",
        }
        for attempt in range(3):  # transient GridServer errors are retried; a persistent failure returns None (callers raise)
            try:
                r = requests.get("https://www.gmrt.org/services/GridServer", params=params, timeout=180)
                if r.ok and len(r.content) >= 500:
                    break
            except requests.RequestException:
                pass
            time.sleep(10)
        else:
            return None
        os.makedirs(os.path.dirname(nc_path), exist_ok=True)  # created on first write, not at import
        with open(nc_path, "wb") as f:
            f.write(r.content)
    ds = xr.open_dataset(nc_path)
    nx, ny = int(ds["dimension"].values[0]), int(ds["dimension"].values[1])
    xr_min, xr_max = float(ds["x_range"].values[0]), float(ds["x_range"].values[1])
    yr_min, yr_max = float(ds["y_range"].values[0]), float(ds["y_range"].values[1])
    z = ds["z"].values.reshape((ny, nx))[::-1, :]
    dx_m = float(ds["spacing"].values[0]) * 111320.0 * max(np.cos(np.radians(lat)), 0.15)
    return {
        "z": z, "nx": nx, "ny": ny, "dx_m": dx_m,
        "lon": np.linspace(xr_min, xr_max, nx),
        "lat": np.linspace(yr_min, yr_max, ny),
        "path": nc_path,
    }


def fetch_gmrt_highres(lon, lat, half_deg=0.22):
    return fetch_gmrt_grid(lon, lat, layer="topo", half_deg=half_deg)


def check_temporal_same_window(plo, pla, peak_2026_m, ds22, ds24, radius_km=6.0):
    """Compare GEBCO 2022 and 2024 against GEBCO 2026 over the exact same r <= radius_km circle."""
    cos_p = max(np.cos(np.radians(pla)), 0.15)
    dlat = (radius_km + 2.0) / 110.574
    dlon = (radius_km + 2.0) / (111.320 * cos_p)
    s22 = slice_lon_wrapped(ds22.sel(lat=slice(pla - dlat, pla + dlat)), plo - dlon, plo + dlon).load()
    s24 = slice_lon_wrapped(ds24.sel(lat=slice(pla - dlat, pla + dlat)), plo - dlon, plo + dlon).load()

    la22, lo22 = s22.coords["lat"].values, wrap_lon_180(s22.coords["lon"].values)
    dx22, dy22 = np.meshgrid(((lo22 - plo + 180.0) % 360.0 - 180.0) * 111.320 * cos_p, (la22 - pla) * 110.574)
    p22_r6 = float(np.max(s22.values[np.hypot(dx22, dy22) <= radius_km]))

    la24, lo24 = s24.coords["lat"].values, wrap_lon_180(s24.coords["lon"].values)
    dx24, dy24 = np.meshgrid(((lo24 - plo + 180.0) % 360.0 - 180.0) * 111.320 * cos_p, (la24 - pla) * 110.574)
    p24_r6 = float(np.max(s24.values[np.hypot(dx24, dy24) <= radius_km]))

    return {
        "peak_2022_m": p22_r6,
        "peak_2024_m": p24_r6,
        "delta_2022_2026_m": float(peak_2026_m) - p22_r6,
        "delta_2024_2026_m": float(peak_2026_m) - p24_r6,
    }
