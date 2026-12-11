"""Stage 2 high-resolution bathymetry, gravity, morphology, and sink-fill caldera analyzer."""

import heapq
from pathlib import Path
import os
import numpy as np
import xarray as xr
from scipy import ndimage
from scipy.optimize import curve_fit

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = str(ROOT_DIR / "data_grids")
CACHE_DIR = str(ROOT_DIR / "data_cache")

GEBCO_2026_ELEV_URL = "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2026/sub_ice_topography_bathymetry/netcdf/GEBCO_2026_sub_ice.nc"
GEBCO_2026_TID_URL = "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2026/type_identifier_grid/netcdf/gebco_2026_tid.nc"


def wrap_lon_180(lon):
    return ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0


def slice_lon_wrapped(da, lon_min, lon_max):
    """Slice a DataArray along lon in [-180, 180] handling antimeridian wrap cleanly."""
    if lon_min >= -180.0 and lon_max <= 180.0:
        return da.sel(lon=slice(lon_min, lon_max))
    elif lon_min < -180.0:
        part1 = da.sel(lon=slice(lon_min + 360.0, 180.0))
        part2 = da.sel(lon=slice(-180.0, lon_max))
        p1_lon = part1.coords["lon"].values - 360.0
        part1 = part1.assign_coords(lon=p1_lon)
        return xr.concat([part1, part2], dim="lon")
    else:
        part1 = da.sel(lon=slice(lon_min, 180.0))
        part2 = da.sel(lon=slice(-180.0, lon_max - 360.0))
        p2_lon = part2.coords["lon"].values + 360.0
        part2 = part2.assign_coords(lon=p2_lon)
        return xr.concat([part1, part2], dim="lon")


class OceanDatasets:
    def __init__(self, use_opendap=True):
        self.topo = xr.open_dataset(f"{DATA_DIR}/topo_27.1.nc")["z"]
        self.curv = xr.open_dataset(f"{DATA_DIR}/curv_34.1.nc")["z"]
        self.sid = xr.open_dataset(f"{DATA_DIR}/SID_V2.7.nc")["z"]
        self.use_opendap = use_opendap
        self._gebco_elev = None
        self._gebco_tid = None

    @property
    def gebco_elev(self):
        if self._gebco_elev is None:
            self._gebco_elev = xr.open_dataset(GEBCO_2026_ELEV_URL, engine="netcdf4")["elevation"]
        return self._gebco_elev

    @property
    def gebco_tid(self):
        if self._gebco_tid is None:
            self._gebco_tid = xr.open_dataset(GEBCO_2026_TID_URL, engine="netcdf4")["tid"]
        return self._gebco_tid

    def fetch_cutout(self, lon0, lat0, half_km=65.0):
        lon0 = float(wrap_lon_180(lon0))
        lat0 = float(lat0)
        cos_lat = max(np.cos(np.radians(lat0)), 0.15)
        dlat = half_km / 110.574
        dlon = half_km / (111.320 * cos_lat)
        lat_min = max(-85.0, lat0 - dlat)
        lat_max = min(85.0, lat0 + dlat)
        lon_min = lon0 - dlon
        lon_max = lon0 + dlon

        key = f"{lon0:.4f}_{lat0:.4f}_{half_km:.1f}".replace("-", "m")
        cache_path = f"{CACHE_DIR}/cutout_{key}.npz"
        if os.path.exists(cache_path):
            d = np.load(cache_path)
            return {k: d[k] for k in d.files}

        if not self.use_opendap:
            raise FileNotFoundError(f"Offline mode and cutout cache missing: {cache_path}")

        topo_sub = slice_lon_wrapped(self.topo.sel(lat=slice(lat_min, lat_max)), lon_min, lon_max).load()
        curv_sub = slice_lon_wrapped(self.curv.sel(lat=slice(lat_min, lat_max)), lon_min, lon_max).load()
        sid_sub = slice_lon_wrapped(self.sid.sel(lat=slice(lat_min, lat_max)), lon_min, lon_max).load()

        g_elev = slice_lon_wrapped(self.gebco_elev.sel(lat=slice(lat_min, lat_max)), lon_min, lon_max).load()
        g_tid = slice_lon_wrapped(self.gebco_tid.sel(lat=slice(lat_min, lat_max)), lon_min, lon_max).load()
        elev_hr = g_elev.values.astype(np.float32)
        tid_hr = g_tid.values.astype(np.int16)
        lat_hr = g_elev.coords["lat"].values.astype(np.float64)
        lon_hr = g_elev.coords["lon"].values.astype(np.float64)

        payload = {
            "lon0": np.array(lon0),
            "lat0": np.array(lat0),
            "elev_hr": elev_hr,
            "tid_hr": tid_hr,
            "lat_hr": lat_hr,
            "lon_hr": lon_hr,
            "sid_15s": sid_sub.values.astype(np.int32),
            "lat_sid": sid_sub.coords["lat"].values.astype(np.float64),
            "lon_sid": sid_sub.coords["lon"].values.astype(np.float64),
            "topo_1m": topo_sub.values.astype(np.float32),
            "curv_1m": curv_sub.values.astype(np.float32),
            "lat_1m": topo_sub.coords["lat"].values.astype(np.float64),
            "lon_1m": topo_sub.coords["lon"].values.astype(np.float64),
        }
        os.makedirs(CACHE_DIR, exist_ok=True)  # created on first write, not at import
        np.savez_compressed(cache_path, **payload)
        return payload


def _bilinear_sample(grid, x_arr, y_arr, x_q, y_q):
    """Fast vectorized bilinear interpolation on regular rectilinear grid."""
    ix = np.interp(x_q, x_arr, np.arange(len(x_arr)))
    iy = np.interp(y_q, y_arr, np.arange(len(y_arr)))
    ix0 = np.clip(np.floor(ix).astype(int), 0, len(x_arr) - 2)
    iy0 = np.clip(np.floor(iy).astype(int), 0, len(y_arr) - 2)
    fx = np.clip(ix - ix0, 0.0, 1.0)
    fy = np.clip(iy - iy0, 0.0, 1.0)
    v00 = grid[iy0, ix0]
    v01 = grid[iy0, ix0 + 1]
    v10 = grid[iy0 + 1, ix0]
    v11 = grid[iy0 + 1, ix0 + 1]
    return (
        v00 * (1 - fx) * (1 - fy)
        + v01 * fx * (1 - fy)
        + v10 * (1 - fx) * fy
        + v11 * fx * fy
    )


def priority_flood_sink_depth(patch):
    """Exact Barnes et al. (2014) priority-flood depression depth (spill_elev - elev)."""
    ny, nx = patch.shape
    filled = np.empty_like(patch, dtype=np.float64)
    vis = np.zeros((ny, nx), dtype=bool)
    hq = []
    for y in range(ny):
        for x in (0, nx - 1):
            vis[y, x] = True
            heapq.heappush(hq, (float(patch[y, x]), y, x))
    for x in range(1, nx - 1):
        for y in (0, ny - 1):
            vis[y, x] = True
            heapq.heappush(hq, (float(patch[y, x]), y, x))
    while hq:
        z_cur, y, x = heapq.heappop(hq)
        filled[y, x] = z_cur
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < ny and 0 <= xx < nx and not vis[yy, xx]:
                vis[yy, xx] = True
                heapq.heappush(hq, (max(z_cur, float(patch[yy, xx])), yy, xx))
    return filled - patch


def analyze_candidate(
    cutout,
    peak_search_km=6.0,
    min_height_m=1000.0,
    min_snr=8.0,
    min_plain_snr=5.0,
    noise_floor_m=25.0,
    max_base_depth_m=-1500.0,
):
    """Run full physical morphology, SNR, sink-fill caldera, gravity, and artifact checks on a cutout."""
    lon0 = float(cutout["lon0"])
    lat0 = float(cutout["lat0"])
    elev = cutout["elev_hr"].astype(np.float64)
    tid = cutout["tid_hr"]
    lat_hr = cutout["lat_hr"]
    lon_hr = cutout["lon_hr"]

    cos_lat0 = max(np.cos(np.radians(lat0)), 0.15)
    dx_hr = wrap_lon_180(lon_hr[None, :] - lon0) * 111.320 * cos_lat0
    dy_hr = (lat_hr[:, None] - lat0) * 110.574
    r_seed = np.hypot(dx_hr, dy_hr)

    # 1. Refine summit peak within peak_search_km of seed
    core_mask = r_seed <= peak_search_km
    if not np.any(core_mask):
        return {"pass_all": False, "reject_reason": "NO_CORE_PIXELS"}
    masked_core = np.where(core_mask, elev, -1e9)
    iy_p, ix_p = np.unravel_index(np.argmax(masked_core), elev.shape)
    peak_elev_m = float(elev[iy_p, ix_p])
    peak_lon = float(wrap_lon_180(lon_hr[ix_p]))
    peak_lat = float(lat_hr[iy_p])
    seed_offset_km = float(r_seed[iy_p, ix_p])

    if peak_elev_m >= -100.0:
        return {
            "pass_all": False, "reject_reason": "EMERGENT_ISLAND_OR_LAND",
            "peak_lon": peak_lon, "peak_lat": peak_lat, "peak_elev_m": peak_elev_m,
        }

    # Re-center coordinates around refined summit peak
    cos_p = max(np.cos(np.radians(peak_lat)), 0.15)
    dx_km_1d = wrap_lon_180(lon_hr - peak_lon) * 111.320 * cos_p
    dy_km_1d = (lat_hr - lat_hr[iy_p]) * 110.574
    dx_km, dy_km = np.meshgrid(dx_km_1d, dy_km_1d)
    r_km = np.hypot(dx_km, dy_km)

    # Pixel physical area (km^2) at peak_lat
    dlat_deg = abs(float(np.median(np.diff(lat_hr))))
    dlon_deg = abs(float(np.median(np.diff(lon_hr))))
    px_dy_km = dlat_deg * 110.574
    px_dx_km = dlon_deg * 111.320 * cos_p
    px_area_km2 = px_dx_km * px_dy_km

    # Neighbor dominance check (2 < r <= 20 km)
    nbr20_mask = (r_km > 2.0) & (r_km <= 20.0)
    if np.any(nbr20_mask):
        masked_nbr = np.where(nbr20_mask, elev, -1e9)
        ny_n, nx_n = np.unravel_index(np.argmax(masked_nbr), elev.shape)
        nbr20_max_m = float(elev[ny_n, nx_n])
        nbr20_dist_km = float(r_km[ny_n, nx_n])
    else:
        nbr20_max_m = peak_elev_m
        nbr20_dist_km = np.nan

    # 2. Robust abyssal background in annulus r in [28, 55] km (submerged ocean pixels < -100 m)
    ann_mask = (r_km >= 28.0) & (r_km <= 55.0) & (elev < -100.0)
    if np.sum(ann_mask) < 50:
        ann_mask = (r_km >= 22.0) & (r_km <= 55.0) & (elev < -100.0)
    ann_vals = elev[ann_mask]
    ann_dx = dx_km[ann_mask]
    ann_dy = dy_km[ann_mask]
    if len(ann_vals) < 30:
        return {
            "pass_all": False, "reject_reason": "INSUFFICIENT_OCEAN_BACKGROUND",
            "peak_lon": peak_lon, "peak_lat": peak_lat, "peak_elev_m": peak_elev_m,
        }
    q65 = float(np.percentile(ann_vals, 65))
    med0 = float(np.median(ann_vals))
    mad0 = float(1.4826 * np.median(np.abs(ann_vals - med0)))
    clip_thr = max(q65, med0) + 1.5 * max(mad0, 30.0)
    keep = ann_vals <= clip_thr
    if np.sum(keep) < 25:
        keep = np.ones_like(ann_vals, dtype=bool)
    clipped = ann_vals[keep]
    base_depth_m = float(np.median(clipped))

    # Plain un-detrended MAD & plane-detrended residual MAD
    plain_mad_m = float(1.4826 * np.median(np.abs(clipped - base_depth_m)))
    sigma_plain_m = max(plain_mad_m, noise_floor_m)

    A_mat = np.column_stack([np.ones(np.sum(keep)), ann_dx[keep], ann_dy[keep]])
    coef, _, _, _ = np.linalg.lstsq(A_mat, clipped, rcond=None)
    plane_slope_m_km = float(np.hypot(coef[1], coef[2]))
    resid = clipped - A_mat @ coef
    bg_mad_m = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
    sigma_bg_m = max(bg_mad_m, noise_floor_m)

    height_m = peak_elev_m - base_depth_m
    snr = height_m / sigma_bg_m
    snr_plain = height_m / sigma_plain_m

    # Multibeam-only (TID == 11) background relief & azimuthal enclosure
    mb_ann = (tid == 11) & (r_km >= 14.0) & (r_km <= 55.0) & (elev < -100.0)
    mb_ann_far = (tid == 11) & (r_km >= 24.0) & (r_km <= 55.0) & (elev < -100.0)
    if np.sum(mb_ann_far) >= 100:
        mb_bg_vals = elev[mb_ann_far]
    elif np.sum(mb_ann) >= 50:
        mb_bg_vals = elev[mb_ann]
    else:
        mb_bg_vals = np.array([])

    if len(mb_bg_vals) >= 50:
        q65_mb = float(np.percentile(mb_bg_vals, 65))
        med_mb = float(np.median(mb_bg_vals))
        mad_mb = float(1.4826 * np.median(np.abs(mb_bg_vals - med_mb)))
        kept_mb = mb_bg_vals[mb_bg_vals <= max(q65_mb, med_mb) + 1.5 * max(mad_mb, 30.0)]
        mb_bg_m = float(np.median(kept_mb)) if len(kept_mb) >= 20 else med_mb
        height_mb_only_m = peak_elev_m - mb_bg_m
    else:
        mb_bg_m = np.nan
        height_mb_only_m = np.nan
    tid11_ann_far_n = int(np.sum(mb_ann_far))
    tid11_ann_frac = float(np.mean(tid[ann_mask] == 11))

    ang = np.degrees(np.arctan2(dy_km, dx_km)) % 360.0
    mb_ring = (tid == 11) & (r_km >= 6.0) & (r_km <= 25.0)
    mb_az_bins_12 = len(set(int(a // 30) for a in ang[mb_ring])) if np.any(mb_ring) else 0

    # 1-arcmin topo_27.1 height & curv_34.1 VGG (both r<=8km max and exact summit-node VGG)
    topo_1m = cutout["topo_1m"].astype(np.float64)
    curv_1m = cutout["curv_1m"].astype(np.float64)
    lat_1m = cutout["lat_1m"]
    lon_1m = cutout["lon_1m"]
    dx_1m = wrap_lon_180(lon_1m[None, :] - peak_lon) * 111.320 * cos_p
    dy_1m = (lat_1m[:, None] - lat_hr[iy_p]) * 110.574
    r_1m = np.hypot(dx_1m, dy_1m)

    core_1m = r_1m <= 6.0
    topo1m_peak = float(np.max(topo_1m[core_1m])) if np.any(core_1m) else np.nan
    ann_1m = (r_1m >= 28.0) & (r_1m <= 55.0) & (topo_1m < -100.0)
    topo1m_bg = float(np.median(topo_1m[ann_1m])) if np.any(ann_1m) else np.nan
    height_1m = topo1m_peak - topo1m_bg

    vgg_core = r_1m <= 8.0
    vgg_ann = (r_1m >= 28.0) & (r_1m <= 55.0)
    vgg_peak_E = float(np.max(curv_1m[vgg_core])) if np.any(vgg_core) else np.nan
    vgg_vals_ann = curv_1m[vgg_ann] if np.any(vgg_ann) else np.array([0.0])
    vgg_med = float(np.median(vgg_vals_ann))
    vgg_mad = max(float(1.4826 * np.median(np.abs(vgg_vals_ann - vgg_med))), 2.0)
    vgg_snr = (vgg_peak_E - vgg_med) / vgg_mad

    # Exact summit-node VGG (bilinear interpolation on 1-arcmin curv_34.1 centered on peak_lon)
    lon_1m_rel = wrap_lon_180(lon_1m - peak_lon)
    ord_1m = np.argsort(lon_1m_rel)
    lon_1m_sorted = lon_1m_rel[ord_1m]
    curv_1m_sorted = curv_1m[:, ord_1m]
    lat_1m_sorted = lat_1m if lat_1m[1] > lat_1m[0] else lat_1m[::-1]
    if lat_1m[1] < lat_1m[0]:
        curv_1m_sorted = curv_1m_sorted[::-1, :]
    vgg_summit_E = float(_bilinear_sample(curv_1m_sorted, lon_1m_sorted, lat_1m_sorted, np.array([0.0]), np.array([peak_lat]))[0])
    vgg_summit_snr = (vgg_summit_E - vgg_med) / vgg_mad

    m_v15 = r_1m <= 15.0
    if np.any(m_v15):
        c_masked = np.where(m_v15, curv_1m, -1e9)
        vy, vx = np.unravel_index(np.argmax(c_masked), curv_1m.shape)
        vgg_max_15km_E = float(curv_1m[vy, vx])
        vgg_offset_km = float(r_1m[vy, vx])
    else:
        vgg_max_15km_E, vgg_offset_km = np.nan, np.nan

    # 3. Radial azimuthal morphology (16 rays, r = 0..40 km in 0.5 km steps)
    r_grid = np.arange(0.0, 40.5, 0.5)
    thetas = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    r_half_rays, r_base_rays, prom_rays = [], [], []

    lon_off_deg_per_km = 1.0 / (111.320 * cos_p)
    lat_off_deg_per_km = 1.0 / 110.574

    lon_asc = lon_hr if lon_hr[1] > lon_hr[0] else lon_hr[::-1]
    lat_asc = lat_hr if lat_hr[1] > lat_hr[0] else lat_hr[::-1]
    elev_asc = elev
    if lat_hr[1] < lat_hr[0]:
        elev_asc = elev_asc[::-1, :]
    if lon_hr[1] < lon_hr[0]:
        elev_asc = elev_asc[:, ::-1]

    radial_profiles = []
    ray11_base_16 = 0
    for th in thetas:
        xq = lon_hr[ix_p] + r_grid * np.cos(th) * lon_off_deg_per_km
        yq = lat_hr[iy_p] + r_grid * np.sin(th) * lat_off_deg_per_km
        prof = _bilinear_sample(elev_asc, lon_asc, lat_asc, xq, yq)
        radial_profiles.append(prof)
        if height_m > 50.0:
            prof35 = prof[r_grid <= 35.0]
            min35 = float(np.min(prof35))
            prom = (peak_elev_m - min35) / height_m
            prom_rays.append(prom)

            half_thr = base_depth_m + 0.50 * height_m
            below_half = np.where(prof <= half_thr)[0]
            r_half_rays.append(float(r_grid[below_half[0]]) if len(below_half) else np.nan)

            base_thr = base_depth_m + 0.15 * height_m
            below_base = np.where((prof <= base_thr) & (r_grid >= 1.5))[0]
            if len(below_base):
                r_base_rays.append(float(r_grid[below_base[0]]))
            elif prom >= 0.60:
                r_base_rays.append(float(r_grid[np.argmin(prof35)]))
            else:
                r_base_rays.append(np.nan)

            # Check if this ray reaches base (elev <= base + 0.40 * H) inside TID == 11
            ux, uy = np.cos(th), np.sin(th)
            proj = dx_km * ux + dy_km * uy
            perp = np.abs(-dx_km * uy + dy_km * ux)
            ray_mb = (proj >= 1.5) & (proj <= 35.0) & (perp <= 0.7) & (tid == 11)
            if np.any(ray_mb) and float(np.min(elev[ray_mb])) <= (base_depth_m + 0.40 * height_m):
                ray11_base_16 += 1
        else:
            prom_rays.append(0.0)
            r_half_rays.append(np.nan)
            r_base_rays.append(np.nan)

    radial_profiles = np.array(radial_profiles)
    median_profile = np.median(radial_profiles, axis=0)

    n_drop_60 = int(np.sum(np.array(prom_rays) >= 0.60))
    n_drop_75 = int(np.sum(np.array(prom_rays) >= 0.75))
    min_prom_az = float(np.min(prom_rays)) if prom_rays else 0.0
    r_half_km = float(np.nanmedian(r_half_rays)) if np.any(np.isfinite(r_half_rays)) else np.nan
    r_base_km = float(np.nanmedian(r_base_rays)) if np.any(np.isfinite(r_base_rays)) else np.nan
    d_base_km = 2.0 * r_base_km if np.isfinite(r_base_km) else np.nan

    r_gauss_3sig_km = np.nan
    if height_m > 200.0:
        try:
            mask_fit = r_grid <= 30.0
            popt, _ = curve_fit(
                lambda r, a, s: base_depth_m + a * np.exp(-0.5 * (r / s) ** 2),
                r_grid[mask_fit],
                median_profile[mask_fit],
                p0=[height_m, max(r_half_km if np.isfinite(r_half_km) else 6.0, 2.0)],
                bounds=([100.0, 0.5], [10000.0, 25.0]),
                maxfev=1000,
            )
            r_gauss_3sig_km = float(3.0 * popt[1])
        except Exception:
            pass

    # 4. 2D Connected Half-Height Component & PCA Elongation
    half_mask = (elev >= (base_depth_m + 0.50 * height_m)) & (r_km <= 35.0) if height_m > 0 else np.zeros_like(elev, dtype=bool)
    lbl, _ = ndimage.label(half_mask, structure=np.ones((3, 3), dtype=int))
    peak_lbl = int(lbl[iy_p, ix_p])
    if peak_lbl > 0:
        comp = (lbl == peak_lbl)
        n_pix_half = int(np.sum(comp))
        area_half_km2 = float(n_pix_half * px_area_km2)
        xs_c = dx_km[comp]
        ys_c = dy_km[comp]
        if len(xs_c) >= 4:
            cov = np.cov(np.vstack([xs_c, ys_c]))
            evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
            aspect_ratio = float(np.sqrt(max(evals[0], 1e-4) / max(evals[1], 0.04)))
        else:
            aspect_ratio = 99.0
    else:
        n_pix_half = 0
        area_half_km2 = 0.0
        aspect_ratio = 99.0

    # 4b. Basal 30%-height & 16-km VGG lineament / fracture-zone compactness checks
    if height_m > 0:
        elev_s3 = ndimage.uniform_filter(elev, size=3)
        q30_mask = (elev_s3 >= (base_depth_m + 0.30 * height_m)) & (r_km <= 35.0)
        lbl30, _ = ndimage.label(q30_mask, structure=np.ones((3, 3), dtype=int))
        pl30 = int(lbl30[iy_p, ix_p])
        if pl30 > 0:
            c30 = (lbl30 == pl30)
            r_30_max_km = float(np.max(r_km[c30]))
            xs30, ys30 = dx_km[c30], dy_km[c30]
            if len(xs30) >= 6:
                ev30 = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs30, ys30]))))[::-1]
                ar_30 = float(np.sqrt(max(ev30[0], 1e-4) / max(ev30[1], 0.09)))
            else:
                ar_30 = 99.0
        else:
            ar_30, r_30_max_km = 99.0, 99.0
    else:
        ar_30, r_30_max_km = 99.0, 99.0

    if np.isfinite(vgg_peak_E) and vgg_peak_E > 0.0:
        vgg_mask50 = (curv_1m >= 0.50 * vgg_peak_E) & (r_1m <= 30.0)
        lblv, _ = ndimage.label(vgg_mask50, structure=np.ones((3, 3), dtype=int))
        vy_pk, vx_pk = np.unravel_index(np.argmax(np.where(r_1m <= 8.0, curv_1m, -1e9)), curv_1m.shape)
        vl_pk = int(lblv[vy_pk, vx_pk])
        if vl_pk > 0:
            vc = (lblv == vl_pk)
            r_vgg_max_km = float(np.max(r_1m[vc]))
            dx_1m_2d = np.broadcast_to(dx_1m, curv_1m.shape)
            dy_1m_2d = np.broadcast_to(dy_1m, curv_1m.shape)
            xsv, ysv = dx_1m_2d[vc], dy_1m_2d[vc]
            if len(xsv) >= 4:
                evv = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xsv, ysv]))))[::-1]
                ar_vgg = float(np.sqrt(max(evv[0], 1e-4) / max(evv[1], 0.5)))
            else:
                ar_vgg = 1.0
        else:
            ar_vgg, r_vgg_max_km = 99.0, 99.0
    else:
        ar_vgg, r_vgg_max_km = 99.0, 99.0

    summit_75_px = int(np.sum((elev >= (base_depth_m + 0.75 * height_m)) & (r_km <= 12.0))) if height_m > 0 else 0

    # 5. Slope & Single-Pixel Spike / Seam Jump Guard
    gy, gx = np.gradient(elev, px_dy_km * 1000.0, px_dx_km * 1000.0)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    core_10km = r_km <= 10.0
    max_slope_deg = float(np.max(slope_deg[core_10km])) if np.any(core_10km) else 0.0
    p95_slope_deg = float(np.percentile(slope_deg[core_10km], 95)) if np.any(core_10km) else 0.0

    y_lo, y_hi = max(0, iy_p - 1), min(elev.shape[0], iy_p + 2)
    x_lo, x_hi = max(0, ix_p - 1), min(elev.shape[1], ix_p + 2)
    nb_vals = elev[y_lo:y_hi, x_lo:x_hi]
    nb_other = nb_vals[nb_vals != peak_elev_m]
    second_highest_m = float(np.max(nb_other)) if len(nb_other) else peak_elev_m
    spike_drop_frac = (peak_elev_m - second_highest_m) / max(height_m, 1.0)

    # 6. Priority-Flood (Barnes et al. 2014) Enclosed Summit Caldera Verification
    has_caldera = False
    caldera_depth_m = 0.0
    caldera_diam_km = 0.0
    if height_m >= 500.0:
        mx_c = np.abs(dx_km[0, :]) <= 12.0
        my_c = np.abs(dy_km[:, 0]) <= 12.0
        sub_e = elev[np.ix_(my_c, mx_c)]
        sub_r = r_km[np.ix_(my_c, mx_c)]
        sub_t = tid[np.ix_(my_c, mx_c)]
        if sub_e.shape[0] >= 10 and sub_e.shape[1] >= 10:
            sink = priority_flood_sink_depth(sub_e)
            # True summit caldera: enclosed sink inside r<=5km whose spill rim is near the summit (within 250 m of peak)
            spill = sub_e + sink
            valid_sink = (sub_r <= 5.0) & (spill >= peak_elev_m - 250.0) & (sink >= 100.0)
            if np.any(valid_sink):
                max_sink = float(np.max(sink[valid_sink]))
                # Require connected depression (>= 4 px with sink >= 30 m)
                lbl_s, _ = ndimage.label((sub_r <= 6.0) & (sink >= 30.0))
                sy, sx = np.unravel_index(np.argmax(np.where(valid_sink, sink, -1.0)), sink.shape)
                slbl = int(lbl_s[sy, sx])
                n_sink_px = int(np.sum(lbl_s == slbl)) if slbl > 0 else 0
                if n_sink_px >= 4:
                    has_caldera = True
                    caldera_depth_m = max_sink
                    caldera_diam_km = 2.0 * float(np.sqrt(n_sink_px * px_area_km2 / np.pi))

    # 7. Data-Source TID (GEBCO 2026) and SID_V2.7 Fractions within edifice footprint
    r_eval = min(max(r_base_km if np.isfinite(r_base_km) else 10.0, 5.0), 25.0)
    edifice_mask = r_km <= r_eval
    core5_mask = r_km <= 5.0
    tid_ed = tid[edifice_mask]
    tid_c5 = tid[core5_mask]
    n_ed = max(len(tid_ed), 1)
    n_c5 = max(len(tid_c5), 1)

    tid11_mb_frac = float(np.sum(tid_ed == 11) / n_ed)
    tid11_mb_core5_frac = float(np.sum(tid_c5 == 11) / n_c5)
    tid11_mb_px = int(np.sum(tid_ed == 11))
    tid10_sb_frac = float(np.sum(tid_ed == 10) / n_ed)
    tid13_iso_frac = float(np.sum(tid_ed == 13) / n_ed)
    tid40_pred_frac = float(np.sum(tid_ed == 40) / n_ed)
    tid44_pregen_frac = float(np.sum(tid_ed == 44) / n_ed)
    peak_tid = int(tid[iy_p, ix_p])

    sid_arr = cutout["sid_15s"]
    lat_sid = cutout["lat_sid"]
    lon_sid = cutout["lon_sid"]
    dx_sid = wrap_lon_180(lon_sid[None, :] - peak_lon) * 111.320 * cos_p
    dy_sid = (lat_sid[:, None] - lat_hr[iy_p]) * 110.574
    r_sid = np.hypot(dx_sid, dy_sid)
    sid_ed = sid_arr[r_sid <= r_eval]
    sid_nonzero_frac = float(np.sum(sid_ed > 0) / max(len(sid_ed), 1))

    # 8. Uniform Physical Decision Gates (identical across ALL controls and survey candidates)
    reasons = []
    if base_depth_m > max_base_depth_m:
        reasons.append("SHALLOW_BASE")
    if height_m < min_height_m:
        reasons.append("LOW_HEIGHT")
    if snr <= min_snr:
        reasons.append("LOW_SNR")
    if snr_plain < min_plain_snr:
        reasons.append("LOW_PLAIN_SNR")
    if not np.isfinite(r_base_km) or r_base_km < 2.0 or r_base_km > 25.0:
        reasons.append("BAD_RADIUS")
    if n_drop_60 < 14 or min_prom_az < 0.50:
        reasons.append("INCOMPLETE_AZIMUTH_RIDGE")
    if aspect_ratio > 2.10:
        reasons.append("ELONGATED_RIDGE_OR_SEAM")
    if ar_30 > 2.25 or r_30_max_km > 20.0 or ar_vgg > 2.50 or r_vgg_max_km > 18.0:
        reasons.append("ELONGATED_BASAL_OR_VGG_LINEAMENT")
    if n_pix_half < 20 or area_half_km2 < 4.0 or summit_75_px < 4:
        reasons.append("SMALL_SPIKE_ARTIFACT")
    if spike_drop_frac > 0.35:
        reasons.append("ISOLATED_1PX_SPIKE")
    if nbr20_max_m > peak_elev_m:
        reasons.append("NON_DOMINANT_FLANK_PEAK")

    has_multibeam_2d = (
        peak_tid == 11
        and tid11_mb_px >= 35
        and tid11_mb_core5_frac >= 0.50
        and ray11_base_16 >= 12
    )
    if not has_multibeam_2d:
        reasons.append("UNCORROBORATED_MULTIBEAM")
    if np.isfinite(height_mb_only_m) and height_mb_only_m < min_height_m:
        reasons.append("SUB1000M_MB_RELIEF")
    # Note: vgg_peak_E checks max VGG within r <= 8.0 km; summit-node VGG is tracked separately in vgg_summit_E.
    if not np.isfinite(vgg_peak_E) or vgg_peak_E < 10.0:
        reasons.append("LOW_OR_NEGATIVE_VGG")

    pass_all = (len(reasons) == 0)
    return {
        "pass_all": pass_all,
        "reject_reason": "PASS" if pass_all else "|".join(reasons),
        "peak_lon": peak_lon,
        "peak_lat": peak_lat,
        "seed_offset_km": seed_offset_km,
        "peak_elev_m": peak_elev_m,
        "base_depth_m": base_depth_m,
        "bg_mad_m": bg_mad_m,
        "sigma_bg_m": sigma_bg_m,
        "plain_mad_m": plain_mad_m,
        "plane_slope_m_km": plane_slope_m_km,
        "height_m": height_m,
        "snr": snr,
        "snr_plain": snr_plain,
        "mb_bg_m": mb_bg_m,
        "height_mb_only_m": height_mb_only_m,
        "tid11_ann_far_n": tid11_ann_far_n,
        "tid11_ann_frac": tid11_ann_frac,
        "mb_az_bins_12": mb_az_bins_12,
        "ray11_base_16": ray11_base_16,
        "nbr20_max_m": nbr20_max_m,
        "nbr20_dist_km": nbr20_dist_km,
        "height_1m_m": height_1m,
        "r_half_km": r_half_km,
        "r_base_km": r_base_km,
        "d_base_km": d_base_km,
        "r_gauss_3sig_km": r_gauss_3sig_km,
        "n_drop_60": n_drop_60,
        "n_drop_75": n_drop_75,
        "min_prom_az": min_prom_az,
        "aspect_ratio": aspect_ratio,
        "ar_30": ar_30,
        "r_30_max_km": r_30_max_km,
        "ar_vgg": ar_vgg,
        "r_vgg_max_km": r_vgg_max_km,
        "n_pix_half": n_pix_half,
        "area_half_km2": area_half_km2,
        "summit_75_px": summit_75_px,
        "max_slope_deg": max_slope_deg,
        "p95_slope_deg": p95_slope_deg,
        "spike_drop_frac": spike_drop_frac,
        "has_caldera": has_caldera,
        "caldera_depth_m": caldera_depth_m,
        "caldera_diam_km": caldera_diam_km,
        "vgg_peak_E": vgg_peak_E,
        "vgg_snr": vgg_snr,
        "vgg_summit_E": vgg_summit_E,
        "vgg_summit_snr": vgg_summit_snr,
        "vgg_max_15km_E": vgg_max_15km_E,
        "vgg_offset_km": vgg_offset_km,
        "peak_tid": peak_tid,
        "tid11_mb_frac": tid11_mb_frac,
        "tid11_mb_core5_frac": tid11_mb_core5_frac,
        "tid11_mb_px": tid11_mb_px,
        "tid10_sb_frac": tid10_sb_frac,
        "tid13_iso_frac": tid13_iso_frac,
        "tid40_pred_frac": tid40_pred_frac,
        "tid44_pregen_frac": tid44_pregen_frac,
        "sid_nonzero_frac": sid_nonzero_frac,
    }
