"""Unified 5-catalog + Yesson-knoll seamount loader and spherical distance matcher.

SCUFN line and polygon edges are treated as great-circle arcs between their vertices. Distances are exact for that
representation only: if a long gazetteer segment is meant as a straight line in lon/lat (planar), the distance to it
differs slightly from the arc distance computed here.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import shapefile
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0088
ROOT_DIR = Path(__file__).resolve().parent


def lonlat_to_xyz(lon_deg, lat_deg):
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    clat = np.cos(lat)
    return np.column_stack([clat * np.cos(lon), clat * np.sin(lon), np.sin(lat)])


def chord_to_km(chord):
    c = np.clip(np.asarray(chord, dtype=np.float64) * 0.5, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(c)


def great_circle_km(lon1, lat1, lon2, lat2):
    lon1_r, lat1_r = np.radians(lon1), np.radians(lat1)
    lon2_r, lat2_r = np.radians(lon2), np.radians(lat2)
    dlon = lon2_r - lon1_r
    dlat = lat2_r - lat1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def point_in_ring(lon, lat, ring):
    """Antipode-safe ray-casting point-in-polygon with continuous sequential lon unwrapping."""
    arr = np.asarray(ring, dtype=np.float64)
    if len(arr) < 3:
        return False
    ys = arr[:, 1] - lat
    if ys.min() > 0.0 or ys.max() < 0.0:
        return False
    lons = arr[:, 0]
    diffs = ((np.diff(lons) + 180.0) % 360.0) - 180.0
    unwrapped = np.empty_like(lons)
    unwrapped[0] = lons[0]
    unwrapped[1:] = lons[0] + np.cumsum(diffs)
    mid_lon = 0.5 * (unwrapped.min() + unwrapped.max())
    shift = ((mid_lon - lon + 180.0) % 360.0) - 180.0 - mid_lon
    xs = unwrapped + shift
    if xs.min() > 0.0 or xs.max() < 0.0:
        return False
    inside = False
    n = len(xs)
    j = n - 1
    for i in range(n):
        xi, yi = xs[i], ys[i]
        xj, yj = xs[j], ys[j]
        if (yi > 0) != (yj > 0):
            x_int = (xj - xi) * (-yi) / (yj - yi + 1e-30) + xi
            if 0.0 < x_int:
                inside = not inside
        j = i
    return inside


def _point_to_arc_km(p_xyz, a_xyz, b_xyz):
    """Exact spherical great-circle distance (km) from point p to minor arc [a, b]."""
    da = float(np.arccos(np.clip(np.dot(p_xyz, a_xyz), -1.0, 1.0)))
    db = float(np.arccos(np.clip(np.dot(p_xyz, b_xyz), -1.0, 1.0)))
    best = min(da, db)
    n = np.cross(a_xyz, b_xyz)
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        return best * EARTH_RADIUS_KM
    n /= nn
    q = p_xyz - np.dot(p_xyz, n) * n
    nq = float(np.linalg.norm(q))
    if nq < 1e-12:
        return min(best, 0.5 * np.pi) * EARTH_RADIUS_KM
    q /= nq
    ab = float(np.arccos(np.clip(np.dot(a_xyz, b_xyz), -1.0, 1.0)))
    aq = float(np.arccos(np.clip(np.dot(a_xyz, q), -1.0, 1.0)))
    qb = float(np.arccos(np.clip(np.dot(q, b_xyz), -1.0, 1.0)))
    if aq + qb <= ab + 1e-11:
        dq = float(np.arccos(np.clip(np.dot(p_xyz, q), -1.0, 1.0)))
        best = min(best, dq)
    return best * EARTH_RADIUS_KM


def exact_min_rings_edge_km(lon, lat, rings):
    """Exact spherical great-circle distance (km) from (lon, lat) to polygon ring boundaries."""
    px = lonlat_to_xyz([lon], [lat])[0]
    best = float("inf")
    for rg in rings:
        arr = np.asarray(rg, dtype=np.float64)
        if len(arr) < 2:
            continue
        if not np.allclose(arr[0], arr[-1]):
            arr = np.vstack([arr, arr[0]])
        xyz = lonlat_to_xyz(arr[:, 0], arr[:, 1])
        a, b = xyz[:-1], xyz[1:]
        d_verts = float(np.arccos(np.clip(xyz @ px, -1.0, 1.0)).min())
        best = min(best, d_verts * EARTH_RADIUS_KM)
        # Vectorized projection onto minor arcs [a, b]
        n = np.cross(a, b)
        nn = np.linalg.norm(n, axis=1, keepdims=True)
        valid = nn[:, 0] >= 1e-12
        if not np.any(valid):
            continue
        a_v, b_v = a[valid], b[valid]
        n_v = n[valid] / nn[valid]
        q = px[None, :] - (n_v @ px)[:, None] * n_v
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q_ok = nq[:, 0] >= 1e-12
        if not np.any(q_ok):
            continue
        q_v = q[q_ok] / nq[q_ok]
        a_q, b_q = a_v[q_ok], b_v[q_ok]
        ab = np.arccos(np.clip(np.einsum("ij,ij->i", a_q, b_q), -1.0, 1.0))
        aq = np.arccos(np.clip(np.einsum("ij,ij->i", a_q, q_v), -1.0, 1.0))
        qb = np.arccos(np.clip(np.einsum("ij,ij->i", q_v, b_q), -1.0, 1.0))
        on_arc = (aq + qb) <= (ab + 1e-11)
        if np.any(on_arc):
            dq = np.arccos(np.clip(q_v[on_arc] @ px, -1.0, 1.0))
            best = min(best, float(dq.min()) * EARTH_RADIUS_KM)
    return best


def _build_scufn_index(geoms, only_excl=False):
    """Precompute exact spherical point & arc segment tables with triangle-inequality bounds."""
    pt_xyz, pt_fid = [], []
    seg_a, seg_b, seg_mid, seg_half_ang, seg_fid = [], [], [], [], []
    for fid, rec in enumerate(geoms):
        if only_excl and not rec["is_excl"]:
            continue
        for arr in rec["xyz_parts"]:
            if len(arr) == 1:
                pt_xyz.append(arr[0])
                pt_fid.append(fid)
            else:
                for k in range(len(arr) - 1):
                    a, b = arr[k], arr[k + 1]
                    ab_ang = float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))
                    msum = a + b
                    mn = float(np.linalg.norm(msum))
                    if mn < 1e-12:
                        mid = np.cross(a, np.array([0.0, 0.0, 1.0]))
                        if np.linalg.norm(mid) < 1e-6:
                            mid = np.cross(a, np.array([1.0, 0.0, 0.0]))
                        mid /= np.linalg.norm(mid)
                        half_ang = 0.5 * np.pi
                    else:
                        mid = msum / mn
                        half_ang = 0.5 * ab_ang
                    seg_a.append(a)
                    seg_b.append(b)
                    seg_mid.append(mid)
                    seg_half_ang.append(half_ang)
                    seg_fid.append(fid)
    return {
        "pt_xyz": np.asarray(pt_xyz, dtype=np.float64) if pt_xyz else np.zeros((0, 3)),
        "pt_fid": np.asarray(pt_fid, dtype=np.int32),
        "seg_a": np.asarray(seg_a, dtype=np.float64) if seg_a else np.zeros((0, 3)),
        "seg_b": np.asarray(seg_b, dtype=np.float64) if seg_b else np.zeros((0, 3)),
        "seg_mid": np.asarray(seg_mid, dtype=np.float64) if seg_mid else np.zeros((0, 3)),
        "seg_half_ang": np.asarray(seg_half_ang, dtype=np.float64) if seg_half_ang else np.zeros((0,)),
        "seg_fid": np.asarray(seg_fid, dtype=np.int32),
    }


def _exact_global_scufn_distance_km(p_xyz, idx, geoms):
    """Exact global spherical minimum distance (km) using spherical triangle inequality."""
    best_km = float("inf")
    best_fid = -1
    if len(idx["pt_xyz"]) > 0:
        d_pt = np.arccos(np.clip(idx["pt_xyz"] @ p_xyz, -1.0, 1.0)) * EARTH_RADIUS_KM
        j = int(np.argmin(d_pt))
        best_km = float(d_pt[j])
        best_fid = int(idx["pt_fid"][j])
    if len(idx["seg_mid"]) > 0:
        d_mid = np.arccos(np.clip(idx["seg_mid"] @ p_xyz, -1.0, 1.0))
        lb_km = np.maximum(0.0, d_mid - idx["seg_half_ang"]) * EARTH_RADIUS_KM
        order = np.argsort(lb_km)
        for s_i in order:
            if lb_km[s_i] > best_km:
                break
            d_arc = _point_to_arc_km(p_xyz, idx["seg_a"][s_i], idx["seg_b"][s_i])
            if d_arc < best_km:
                best_km = d_arc
                best_fid = int(idx["seg_fid"][s_i])
    return best_km, (geoms[best_fid] if best_fid >= 0 else None)


def _sample_segment_points(coords, step_deg=0.25):
    pts = []
    for i in range(len(coords) - 1):
        x0, y0 = coords[i][:2]
        x1, y1 = coords[i + 1][:2]
        dx = ((x1 - x0 + 180.0) % 360.0) - 180.0
        dy = y1 - y0
        dist = np.hypot(dx, dy)
        n = max(1, int(np.ceil(dist / step_deg)))
        for k in range(n + 1):
            t = k / n
            pts.append((((x0 + t * dx + 180.0) % 360.0) - 180.0, y0 + t * dy))
    return pts


def _read_pangaea_tsv(path):
    with open(path, errors="replace") as f:
        lines = [f.readline() for _ in range(60)]
    skip = next((i + 1 for i, ln in enumerate(lines) if ln.startswith("*/")), 0)
    return pd.read_csv(path, sep="\t", skiprows=skip)


# SCUFN feature classification: positive topographic highs and tectonic linear highs/zones
# (Excludes flat basins, abyssal plains, canyons, valleys, seachannels, fans, holes, gaps, passages)
SCUFN_EXCL_KEYWORDS = (
    "seamount", "guyot", "knoll", "hill", "ridge", "bank", "volcano",
    "caldera", "peak", "pinnacle", "dome", "rise", "spur", "plateau",
    "reef", "cap", "cone", "mound", "promontory", "shoal", "tablemount",
    "pingo", "fracture zone", "trench", "trough", "escarpment", "scarp",
    "rift", "sill", "saddle", "terrace", "shelf", "apron", "borderland",
    "discordance", "finger", "bars", "ground", "levee", "lobe", "slope",
)


class CatalogMatcher:
    def __init__(self, base_dir=None):
        if base_dir is None:
            base_dir = str(ROOT_DIR / "data_catalogs")

        # 1. Gevorgian et al. (2023)
        gev_dir = f"{base_dir}/gevorgian2023/SIO_Seamounts/Seamounts_Modeled"
        frames = []
        for tag in ["good", "tall", "short", "shallow"]:
            df = pd.read_csv(
                f"{gev_dir}/{tag}.xyhrdnc",
                sep=r"\s+",
                header=None,
                names=["lon", "lat", "height_m", "radius_km", "base_depth_m", "name", "charted"],
            )
            df["subset"] = tag
            frames.append(df)
        self.gev = pd.concat(frames, ignore_index=True)
        self.gev["lon"] = ((self.gev["lon"] + 180.0) % 360.0) - 180.0
        self.gev_xyz = lonlat_to_xyz(self.gev["lon"], self.gev["lat"])
        self.gev_tree = cKDTree(self.gev_xyz)
        self._gev_r_km = self.gev["radius_km"].values.astype(np.float64)

        with open(f"{gev_dir}/KW_badlist.txt") as f:
            self.kw_bad = set(line.strip() for line in f if line.strip())

        # 2. Kim & Wessel (2011)
        rows = []
        with open(f"{base_dir}/KWSMTSv01.txt") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or s.startswith(">"):
                    continue
                rows.append(s.split())
        self.kw = pd.DataFrame(
            rows,
            columns=["lon", "lat", "azimuth", "major_km", "minor_km", "height_m", "faa_mgal", "vgg_e", "depth_m", "age_myr", "id"],
        )
        for c in ["lon", "lat", "azimuth", "major_km", "minor_km", "height_m", "faa_mgal", "vgg_e", "depth_m", "age_myr"]:
            self.kw[c] = self.kw[c].astype(float)
        self.kw["lon"] = ((self.kw["lon"] + 180.0) % 360.0) - 180.0
        self.kw["in_badlist"] = self.kw["id"].isin(self.kw_bad)
        self.kw_tree = cKDTree(lonlat_to_xyz(self.kw["lon"], self.kw["lat"]))

        # 3. GEBCO SCUFN Gazetteer (segments and polygon edges as great-circle arcs)
        with open(f"{base_dir}/scufn_gazetteer.json") as f:
            scufn_raw = json.load(f)

        self.scufn_geoms = []
        self.scufn_polygons = []
        self.scufn_high_polygons = []
        sample_pts_excl = []
        scufn_excl_rows = []

        for layer, feats in scufn_raw.items():
            for ft in feats:
                props = ft.get("properties", {})
                name = str(props.get("NAME", ""))
                ftype = str(props.get("TYPE", ""))
                is_excl = any(k in ftype.lower() for k in SCUFN_EXCL_KEYWORDS)
                geom = ft.get("geometry") or {}
                gtype = geom.get("type", "")
                coords = geom.get("coordinates", [])

                xyz_parts = []
                sampled = []
                if gtype == "Point":
                    pt = [coords[0], coords[1]]
                    xyz_parts.append(lonlat_to_xyz([pt[0]], [pt[1]]))
                    sampled.append((pt[0], pt[1]))
                elif gtype == "MultiPoint":
                    for pt in coords:
                        xyz_parts.append(lonlat_to_xyz([pt[0]], [pt[1]]))
                        sampled.append((pt[0], pt[1]))
                elif gtype == "LineString" and len(coords) >= 2:
                    arr = np.asarray(coords, dtype=np.float64)
                    xyz_parts.append(lonlat_to_xyz(arr[:, 0], arr[:, 1]))
                    sampled.extend(_sample_segment_points(coords))
                elif gtype == "MultiLineString":
                    for line in coords:
                        if len(line) >= 2:
                            arr = np.asarray(line, dtype=np.float64)
                            xyz_parts.append(lonlat_to_xyz(arr[:, 0], arr[:, 1]))
                            sampled.extend(_sample_segment_points(line))
                elif gtype == "Polygon" and coords:
                    outer = coords[0]
                    if len(outer) >= 3:
                        if outer[0][:2] != outer[-1][:2]:
                            outer = list(outer) + [outer[0]]
                        arr = np.asarray(outer, dtype=np.float64)
                        xyz_parts.append(lonlat_to_xyz(arr[:, 0], arr[:, 1]))
                        self.scufn_polygons.append((name, ftype, outer))
                        if is_excl:
                            self.scufn_high_polygons.append((name, ftype, outer))
                        sampled.extend(_sample_segment_points(outer))
                elif gtype == "MultiPolygon":
                    for poly in coords:
                        if poly and len(poly[0]) >= 3:
                            outer = poly[0]
                            if outer[0][:2] != outer[-1][:2]:
                                outer = list(outer) + [outer[0]]
                            arr = np.asarray(outer, dtype=np.float64)
                            xyz_parts.append(lonlat_to_xyz(arr[:, 0], arr[:, 1]))
                            self.scufn_polygons.append((name, ftype, outer))
                            if is_excl:
                                self.scufn_high_polygons.append((name, ftype, outer))
                            sampled.extend(_sample_segment_points(outer))

                if not xyz_parts:
                    continue
                self.scufn_geoms.append({
                    "name": name, "type": ftype, "layer": layer,
                    "is_excl": is_excl, "xyz_parts": xyz_parts,
                })
                if is_excl:
                    for lo, la in sampled:
                        lo_w = ((lo + 180.0) % 360.0) - 180.0
                        sample_pts_excl.append((lo_w, la))
                        scufn_excl_rows.append((lo_w, la, name, ftype, layer))

        self.scufn_high_df = pd.DataFrame(scufn_excl_rows, columns=["lon", "lat", "name", "type", "layer"])
        self.scufn_high_tree = cKDTree(lonlat_to_xyz(
            [p[0] for p in sample_pts_excl], [p[1] for p in sample_pts_excl]
        ))
        self._scufn_excl_idx = _build_scufn_index(self.scufn_geoms, only_excl=True)
        self._scufn_all_idx = _build_scufn_index(self.scufn_geoms, only_excl=False)

        self._scufn_high_poly_lat = [
            (float(min(p[1] for p in ring)), float(max(p[1] for p in ring)), name, ftype, ring)
            for name, ftype, ring in self.scufn_high_polygons
        ]
        self._scufn_any_poly_lat = [
            (float(min(p[1] for p in ring)), float(max(p[1] for p in ring)), name, ftype, ring)
            for name, ftype, ring in self.scufn_polygons
        ]

        # 4. Yesson et al. (2020) V2 seamounts + base polygons
        sf_y20 = shapefile.Reader(f"{base_dir}/yesson/v2/YessonEtAl2019-Seamounts-V2.shp")
        pts_y20 = np.array([sf_y20.shape(i).points[0] for i in range(len(sf_y20))], dtype=np.float64)
        recs_y20 = [r.as_dict() for r in sf_y20.records()]
        self.y20 = pd.DataFrame(recs_y20)
        self.y20["lon"] = ((pts_y20[:, 0] + 180.0) % 360.0) - 180.0
        self.y20["lat"] = pts_y20[:, 1]
        self.y20_tree = cKDTree(lonlat_to_xyz(self.y20["lon"], self.y20["lat"]))

        sf_y20b = shapefile.Reader(f"{base_dir}/yesson/v2/YessonEtAl2019-SeamountBases-V2.shp")
        self.y20_bases = []
        seg_a, seg_b, seg_mid, seg_half = [], [], [], []
        for i in range(len(sf_y20b)):
            sh = sf_y20b.shape(i)
            parts = list(sh.parts) + [len(sh.points)]
            rings = [sh.points[parts[k]:parts[k + 1]] for k in range(len(parts) - 1) if parts[k + 1] - parts[k] >= 3]
            rec = sf_y20b.record(i).as_dict()
            self.y20_bases.append((sh.bbox, rings, rec))
            for rg in rings:
                arr = np.asarray(rg, dtype=np.float64)
                if len(arr) < 2:
                    continue
                if not np.allclose(arr[0], arr[-1]):
                    arr = np.vstack([arr, arr[0]])
                xyz_rg = lonlat_to_xyz(arr[:, 0], arr[:, 1])
                a, b = xyz_rg[:-1], xyz_rg[1:]
                ab = np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1.0, 1.0))
                msum = a + b
                mn = np.linalg.norm(msum, axis=1, keepdims=True)
                degenerate = (mn[:, 0] < 1e-12)
                mid = np.divide(msum, np.maximum(mn, 1e-12))
                if np.any(degenerate):
                    mid[degenerate] = np.array([1.0, 0.0, 0.0])
                seg_a.append(a)
                seg_b.append(b)
                seg_mid.append(mid)
                seg_half.append(np.where(degenerate, 0.5 * np.pi, 0.5 * ab))
        self._y20b_seg_a = np.vstack(seg_a) if seg_a else np.zeros((0, 3))
        self._y20b_seg_b = np.vstack(seg_b) if seg_b else np.zeros((0, 3))
        self._y20b_seg_mid = np.vstack(seg_mid) if seg_mid else np.zeros((0, 3))
        self._y20b_seg_half = np.concatenate(seg_half) if seg_half else np.zeros((0,))

        # 5. Yesson et al. (2011) seamounts & knolls (tracking >= 1,000 m knolls separately)
        self.y11_smt = _read_pangaea_tsv(f"{base_dir}/yesson/yesson2011_seamounts.tsv")
        self.y11_smt["lon"] = ((self.y11_smt["Longitude"] + 180.0) % 360.0) - 180.0
        self.y11_smt_tree = cKDTree(lonlat_to_xyz(self.y11_smt["lon"], self.y11_smt["Latitude"]))

        self.y11_knoll = _read_pangaea_tsv(f"{base_dir}/yesson/yesson2011_knolls.tsv")
        self.y11_knoll["lon"] = ((self.y11_knoll["Longitude"] + 180.0) % 360.0) - 180.0
        self.y11_knoll_tree = cKDTree(lonlat_to_xyz(self.y11_knoll["lon"], self.y11_knoll["Latitude"]))

        self.y11_tall_knoll = self.y11_knoll[self.y11_knoll["Height [m]"] >= 1000.0].reset_index(drop=True)
        self.y11_tall_knoll_tree = cKDTree(lonlat_to_xyz(self.y11_tall_knoll["lon"], self.y11_tall_knoll["Latitude"]))

    def y20_base_min_edge_km(self, p_xyz):
        """Exact global minimum spherical arc distance (km) to any Y20 V2 base polygon edge."""
        if len(self._y20b_seg_mid) == 0:
            return float("inf")
        d_mid = np.arccos(np.clip(self._y20b_seg_mid @ p_xyz, -1.0, 1.0))
        lb_km = np.maximum(0.0, d_mid - self._y20b_seg_half) * EARTH_RADIUS_KM
        k_init = min(32, len(lb_km) - 1)
        seed_idx = np.argpartition(lb_km, k_init)[: k_init + 1]
        best = float("inf")
        for s_i in seed_idx:
            d = _point_to_arc_km(p_xyz, self._y20b_seg_a[s_i], self._y20b_seg_b[s_i])
            if d < best:
                best = d
        for s_i in np.where(lb_km < best)[0]:
            d = _point_to_arc_km(p_xyz, self._y20b_seg_a[s_i], self._y20b_seg_b[s_i])
            if d < best:
                best = d
        return float(best)

    def gev_min_15r_margin_km(self, lon, lat, min_km=25.0):
        """Exact global minimum margin d_k - max(min_km, 1.5 * R_k) across ALL 43,969 Gevorgian entries."""
        p_xyz = lonlat_to_xyz([lon], [lat])[0]
        dots = np.clip(self.gev_xyz @ p_xyz, -1.0, 1.0)
        d_km = np.arccos(dots) * EARTH_RADIUS_KM
        req_km = np.maximum(min_km, 1.5 * self._gev_r_km)
        return float(np.min(d_km - req_km))

    def batch_min_distances(self, lons, lats):
        """Fast cKDTree distances across catalogs for Stage 1 screening."""
        xyz = lonlat_to_xyz(lons, lats)
        d_gev, i_gev = self.gev_tree.query(xyz, k=1)
        d_kw, i_kw = self.kw_tree.query(xyz, k=1)
        d_sc, i_sc = self.scufn_high_tree.query(xyz, k=1)
        d_y20, i_y20 = self.y20_tree.query(xyz, k=1)
        d_y11s, i_y11s = self.y11_smt_tree.query(xyz, k=1)
        return (
            chord_to_km(d_gev), i_gev,
            chord_to_km(d_kw), i_kw,
            chord_to_km(d_sc), i_sc,
            chord_to_km(d_y20), i_y20,
            chord_to_km(d_y11s), i_y11s,
        )

    def batch_tall_knoll_distances(self, lons, lats):
        xyz = lonlat_to_xyz(lons, lats)
        d_tk, i_tk = self.y11_tall_knoll_tree.query(xyz, k=1)
        return chord_to_km(d_tk), i_tk

    def inspect_point(self, lon, lat):
        lon = float(((lon + 180.0) % 360.0) - 180.0)
        lat = float(lat)
        xyz = lonlat_to_xyz([lon], [lat])[0]

        dg, ig = self.gev_tree.query(xyz, k=1)
        dk, ik = self.kw_tree.query(xyz, k=1)
        dy20, iy20 = self.y20_tree.query(xyz, k=1)
        dy11s, iy11s = self.y11_smt_tree.query(xyz, k=1)
        dy11k, iy11k = self.y11_knoll_tree.query(xyz, k=1)
        dy11tk, iy11tk = self.y11_tall_knoll_tree.query(xyz, k=1)
        gev_15r_margin = self.gev_min_15r_margin_km(lon, lat, min_km=25.0)

        # Mathematically exact global spherical distances to SCUFN features
        d_sc_excl, rec_sc_excl = _exact_global_scufn_distance_km(xyz, self._scufn_excl_idx, self.scufn_geoms)
        d_sc_any, rec_sc_any = _exact_global_scufn_distance_km(xyz, self._scufn_all_idx, self.scufn_geoms)

        inside_poly = [
            f"{name} ({ftype})"
            for y0, y1, name, ftype, ring in self._scufn_high_poly_lat
            if y0 <= lat <= y1 and point_in_ring(lon, lat, ring)
        ]

        inside_any_poly = [
            f"{name} ({ftype})"
            for y0, y1, name, ftype, ring in self._scufn_any_poly_lat
            if y0 <= lat <= y1 and point_in_ring(lon, lat, ring)
        ]

        inside_y20_base = []
        for bbox, rings, rec in self.y20_bases:
            if bbox[1] - 0.02 <= lat <= bbox[3] + 0.02 and (
                (bbox[0] - 0.02 <= lon <= bbox[2] + 0.02) or (bbox[0] - 0.02 <= lon + 360.0 <= bbox[2] + 0.02)
            ):
                if (sum(1 for rg in rings if point_in_ring(lon, lat, rg)) % 2) == 1:
                    inside_y20_base.append(str(rec.get("PeakID", "")))
        dist_y20_base = 0.0 if inside_y20_base else self.y20_base_min_edge_km(xyz)

        g_row = self.gev.iloc[ig]
        k_row = self.kw.iloc[ik]
        y20_row = self.y20.iloc[iy20]
        y11s_row = self.y11_smt.iloc[iy11s]
        y11k_row = self.y11_knoll.iloc[iy11k]
        y11tk_row = self.y11_tall_knoll.iloc[iy11tk]

        return {
            "dist_gev_km": float(chord_to_km(dg)),
            "gev_name": str(g_row["name"]),
            "gev_height_m": float(g_row["height_m"]),
            "gev_radius_km": float(g_row["radius_km"]),
            "gev_subset": str(g_row["subset"]),
            "gev_min_15r_margin_km": float(gev_15r_margin),
            "dist_kw_km": float(chord_to_km(dk)),
            "kw_id": str(k_row["id"]),
            "kw_height_m": float(k_row["height_m"]),
            "kw_badlist": bool(k_row["in_badlist"]),
            "dist_scufn_km": 0.0 if inside_poly else float(d_sc_excl),
            "scufn_name": ", ".join(inside_poly) if inside_poly else f"{rec_sc_excl['name']} ({rec_sc_excl['type']})",
            "inside_scufn_poly": bool(inside_poly),
            "dist_scufn_any_km": float(d_sc_any),
            "scufn_any_name": f"{rec_sc_any['name']} ({rec_sc_any['type']})",
            "inside_scufn_any_poly": bool(inside_any_poly),
            "scufn_any_poly_name": ", ".join(inside_any_poly) if inside_any_poly else "NONE",
            "dist_y20_km": float(chord_to_km(dy20)),
            "y20_peak_id": int(y20_row["PeakID"]),
            "y20_height_m": float(y20_row["Height"]),
            "inside_y20_base": bool(inside_y20_base),
            "dist_y20_base_km": float(dist_y20_base),
            "dist_y11_smt_km": float(chord_to_km(dy11s)),
            "y11_smt_id": int(y11s_row["ID"]),
            "y11_smt_height_m": float(y11s_row["Height [m]"]),
            "dist_y11_knoll_km": float(chord_to_km(dy11k)),
            "y11_knoll_height_m": float(y11k_row["Height [m]"]),
            "dist_y11_tall_knoll_km": float(chord_to_km(dy11tk)),
            "y11_tall_knoll_height_m": float(y11tk_row["Height [m]"]),
        }


if __name__ == "__main__":
    cm = CatalogMatcher()
    print(
        f"Loaded Gevorgian={len(cm.gev)}, KW={len(cm.kw)}, "
        f"SCUFN_geoms={len(cm.scufn_geoms)}, Y20={len(cm.y20)}, "
        f"Y11_smt={len(cm.y11_smt)}, Y11_knoll={len(cm.y11_knoll)} (tall>=1km={len(cm.y11_tall_knoll)})"
    )
    for label, lon, lat in [
        ("Davidson", -122.7167, 35.7167),
        ("Rank30 check", -156.114583, -35.839583),
        ("Rank23 check", -167.83125, -3.8479167),
    ]:
        res = cm.inspect_point(lon, lat)
        print(label, "-> scufn_high=", round(res["dist_scufn_km"], 2), res["scufn_name"], "| scufn_any=", round(res["dist_scufn_any_km"], 2), res["scufn_any_name"])
