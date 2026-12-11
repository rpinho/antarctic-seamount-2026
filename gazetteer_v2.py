"""National / regional gazetteer check for all 25 candidates (round 2).

Complements the GEBCO SCUFN gazetteer (already in the catalog distances) with two further public gazetteers:
  - SCAR Composite Gazetteer of Antarctica (placenames.aq REST API, all records)
  - New Zealand Gazetteer (gazetteer.linz.govt.nz/gaz.csv, all records; covers NZ's undersea names)
For each candidate it reports the nearest named place in each gazetteer and every name within 50 km.
Responses are cached in data_cache/gazetteer_v2/; `--offline` reads only the cache; any failure raises.
Output: gazetteer_v2.csv
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from catalog_utils import great_circle_km

ROOT_DIR = Path(__file__).resolve().parent
CACHE = ROOT_DIR / "data_cache" / "gazetteer_v2"
SCAR_URL = "https://placenames.aq/api/place_names"
NZ_URL = "https://gazetteer.linz.govt.nz/gaz.csv"
NEAR_KM = 50.0


def get(name, url, params, offline):
    f = CACHE / name
    if not f.exists():
        if offline:
            raise RuntimeError(f"--offline but {f} is missing")
        r = requests.get(url, params=params, timeout=600)
        r.raise_for_status()
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return f.read_bytes()


def load(offline):
    scar = json.loads(get("scar_all.json", SCAR_URL, {"select": "name_id,place_name_gazetteer,gazetteer,geometry"}, offline))
    s = pd.DataFrame([{"name": d["place_name_gazetteer"] + f" [{d['gazetteer']}]",
                       "lon": d["geometry"]["coordinates"][0], "lat": d["geometry"]["coordinates"][1]}
                      for d in scar if d.get("geometry") and d["geometry"].get("type") == "Point"])
    nz = pd.read_csv(io.BytesIO(get("nz_gaz.csv", NZ_URL, None, offline)), encoding="utf-8-sig", low_memory=False)
    nz = nz.dropna(subset=["crd_latitude", "crd_longitude"])
    n = pd.DataFrame({"name": nz["name"].astype(str) + " (" + nz["feat_type"].astype(str) + ")",
                      "lon": ((nz["crd_longitude"].astype(float) + 180) % 360) - 180, "lat": nz["crd_latitude"].astype(float)})
    if len(s) < 10000 or len(n) < 10000:
        raise RuntimeError(f"gazetteer download looks truncated (SCAR {len(s)}, NZ {len(n)})")
    return {"SCAR_CGA": s, "NZ_GAZETTEER": n}


def compute(offline=False):
    gaz = load(offline)
    cat = pd.read_csv(ROOT_DIR / "audit_all25.csv").sort_values("v1_rank")
    rows = []
    for _, c in cat.iterrows():
        o = {"v1_rank": int(c.v1_rank)}
        for key, g in gaz.items():
            d = great_circle_km(g.lon.values, g.lat.values, float(c.peak_lon), float(c.peak_lat))
            i = int(np.argmin(d))
            o[f"{key}_n_records"] = len(g)
            o[f"{key}_nearest"] = g.name.iloc[i]
            o[f"{key}_nearest_km"] = round(float(d[i]), 1)
            o[f"{key}_within_{NEAR_KM:.0f}km"] = "; ".join(g.name.values[d <= NEAR_KM]) or "NONE"
        rows.append(o)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    df = compute(a.offline)
    df.to_csv(ROOT_DIR / "gazetteer_v2.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
