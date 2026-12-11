"""Traceable bathymetry provenance for candidates whose summit data are not ship swaths listed in GMRT (round 2).

Three public sources are queried; every response is cached in data_cache/provenance_v2/ and any failure raises.

1. IBCSO v2 source-ID grid (Dorschel et al. 2022, PANGAEA 937574: IBCSO_v2_RID_WGS84.tif + IBCSO_v2_metadata.xlsx),
   sampled in a 7x7 cell window at every summit south of 50 S.
2. EMODnet Bathymetry WFS layer `emodnet:source_references` (point-in-polygon at the summit), for candidates in the
   EMODnet domain (here #19).
3. R2R generalized cruise tracks (service.rvdata.us/api/nav_tracks), for named cruises that pass near a summit but
   are not in GMRT's swath list. Generalized tracks are simplified, so distances are approximate (~1-2 km).

`--offline` reads only the cache. Output: provenance_v2.csv (one row per source hit).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import requests
from PIL import Image

from catalog_utils import great_circle_km, point_in_ring

ROOT_DIR = Path(__file__).resolve().parent
CACHE = ROOT_DIR / "data_cache" / "provenance_v2"
IBCSO_RID = "https://download.pangaea.de/dataset/937574/files/IBCSO_v2_RID_WGS84.tif"
IBCSO_META = "https://download.pangaea.de/dataset/937574/files/IBCSO_v2_metadata.xlsx"
EMODNET_WFS = "https://ows.emodnet-bathymetry.eu/wfs"
R2R_TRACK = "https://service.rvdata.us/api/nav_tracks/"
# named cruises that pass near a summit (from the NCEI multibeam index / R2R) but are not in GMRT's swath list
R2R_CRUISES = {11: ["KM1206A", "KM1209", "KM1224"], 22: ["MGLN13MV"], 12: ["NA176"], 13: ["RR1816"], 15: ["NA176", "TN426"]}
EMODNET_CANDIDATES = [19]


def cached_get(name, url, params=None, offline=False, binary=False):
    f = CACHE / name
    if not f.exists():
        if offline:
            raise RuntimeError(f"--offline but {f} is missing")
        r = requests.get(url, params=params, timeout=300)
        r.raise_for_status()
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return f.read_bytes() if binary else f.read_text()


def ibcso(cat, offline):
    tif = CACHE / "IBCSO_v2_RID_WGS84.tif"
    cached_get(tif.name, IBCSO_RID, offline=offline, binary=True)
    cached_get("IBCSO_v2_metadata.xlsx", IBCSO_META, offline=offline, binary=True)
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(tif)
    px = float(im.tag_v2[33550][0])
    lon0, lat0 = float(im.tag_v2[33922][3]), float(im.tag_v2[33922][4])
    rid = np.array(im)
    wb = openpyxl.load_workbook(CACHE / "IBCSO_v2_metadata.xlsx", read_only=True)
    rows = list(wb.active.iter_rows(values_only=True))
    meta = {r[0]: r for r in rows[1:] if r and r[0] is not None}
    out = []
    for _, c in cat[cat.peak_lat < -50].iterrows():
        col, row = int((c.peak_lon - lon0) / px), int((lat0 - c.peak_lat) / px)
        w = rid[row - 3:row + 4, col - 3:col + 4].ravel()
        vals, cnt = np.unique(w, return_counts=True)
        for v, n in zip(vals, cnt):
            m = meta.get(int(v))
            out.append({"v1_rank": int(c.v1_rank), "source": "IBCSO v2 RID", "id": int(v),
                        "detail": f"{m[4]} ({m[5]}, {m[2]}, TID {m[1]})" if m else "not in metadata table",
                        "summit_inside": True, "dist_km": 0.0, "window_frac": round(n / w.size, 2)})
    return out


def emodnet(cat, offline):
    out = []
    for k in EMODNET_CANDIDATES:
        c = cat[cat.v1_rank == k].iloc[0]
        # this server answers lon,lat-ordered BBOX and returns lon,lat coordinates (checked against the summit below)
        b = f"{c.peak_lon - 0.005},{c.peak_lat - 0.005},{c.peak_lon + 0.005},{c.peak_lat + 0.005},EPSG:4326"
        txt = cached_get(f"emodnet_sr_{k:02d}.json", EMODNET_WFS, offline=offline, params={
            "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "TYPENAMES": "emodnet:source_references",
            "OUTPUTFORMAT": "application/json", "COUNT": 100, "BBOX": b})
        seen = set()
        for f in json.loads(txt)["features"]:
            p, g = f["properties"], f["geometry"]
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
            inside = False
            for poly in polys:
                ring = np.asarray(poly[0], dtype=float)
                if not (np.abs(ring[:, 0] - c.peak_lon).min() < 5 and np.abs(ring[:, 1] - c.peak_lat).min() < 5):
                    raise RuntimeError("EMODnet polygon not in lon,lat order near the summit")
                inside |= bool(point_in_ring(float(c.peak_lon), float(c.peak_lat), ring))
            key = (p.get("identifier"), p.get("release"))
            if inside and key not in seen and p.get("type") == "CDI" and p.get("edmo_id"):
                seen.add(key)
                out.append({"v1_rank": k, "source": f"EMODnet source_references (release {p.get('release')})",
                            "id": p.get("identifier"), "detail": f"EDMO {p.get('edmo_id')}; {p.get('metadata_url', '')}",
                            "summit_inside": True, "dist_km": 0.0, "window_frac": np.nan})
    return out


def r2r(cat, offline):
    out = []
    for k, cruises in R2R_CRUISES.items():
        c = cat[cat.v1_rank == k].iloc[0]
        for cid in cruises:
            d = json.loads(cached_get(f"r2r_{cid}.json", R2R_TRACK, params={"cruise_id": cid}, offline=offline))
            if not d.get("data"):
                raise RuntimeError(f"R2R returned no track for {cid}")
            g = d["data"][0]["gis_geom"]
            lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
            best = math.inf
            for L in lines:
                a = np.asarray(L, dtype=float)
                # densify each segment to <= 0.5 km so the vertex distance approximates the segment distance
                for (x0, y0), (x1, y1) in zip(a[:-1], a[1:]):
                    seg = great_circle_km(x0, y0, x1, y1)
                    n = max(2, int(seg / 0.5) + 1)
                    xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
                    best = min(best, float(np.min(great_circle_km(xs, ys, c.peak_lon, c.peak_lat))))
            out.append({"v1_rank": k, "source": "R2R generalized track", "id": cid, "detail": "",
                        "summit_inside": False, "dist_km": round(best, 1), "window_frac": np.nan})
    return out


def compute(offline=False):
    cat = pd.read_csv(ROOT_DIR / "audit_all25.csv")
    rows = ibcso(cat, offline) + emodnet(cat, offline) + r2r(cat, offline)
    return pd.DataFrame(rows).sort_values(["v1_rank", "source"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    df = compute(a.offline)
    df.to_csv(ROOT_DIR / "provenance_v2.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
