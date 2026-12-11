"""Match Channel 1 uncataloged peaks against 1,684 GMRT multibeam swath polygons."""

import json
from pathlib import Path
import time
import shapefile
import pandas as pd
from catalog_utils import point_in_ring

ROOT_DIR = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    df = pd.read_csv(ROOT_DIR / "stage1_global_candidates.csv")
    sub = df[
        (df["height_1m_m"] >= 950)
        & (df["peak_1m_m"] <= -800)
        & (df["bg_1m_m"] <= -2500)
        & (df["dist_gev_km"] >= 25)
        & (df["dist_kw_km"] >= 25)
        & (df["dist_scufn_km"] >= 25)
        & (df.get("dist_y20_km", 999) >= 25)
        & (df.get("dist_y11s_km", 999) >= 25)
        & (df["ar_1m"] <= 2.2)
    ].copy()
    print("Filtered deep-sea 5-cat uncataloged Stage 1:", len(sub))

    sf = shapefile.Reader(str(ROOT_DIR / "data_catalogs/gmrt_swaths/gmrt_swath_polygons.shp"))
    shapes = sf.shapes()
    recs = [r.as_dict() for r in sf.records()]
    precomp = []
    unique_cruises = set()
    for shp, rec in zip(shapes, recs):
        unique_cruises.add(str(rec.get("CRUISE", "")))
        b = shp.bbox
        parts = list(shp.parts) + [len(shp.points)]
        rings = [shp.points[parts[p]:parts[p + 1]] for p in range(len(parts) - 1) if (parts[p + 1] - parts[p]) >= 3]
        yr_s = str(rec.get("START", "0000"))[:4]
        yr = max(int(rec.get("YEAR") or 0), int(yr_s) if yr_s.isdigit() else 0)
        precomp.append((b[0], b[1], b[2], b[3], rings, f"{rec['CRUISE']}({rec['VESSEL']},{yr})", yr))
    print(f"Preloaded {len(precomp)} GMRT swaths in {time.time()-t0:.1f}s")

    gmrt_hits = []
    for _, r in sub.iterrows():
        lo, la = float(r["lon"]), float(r["lat"])
        cruises = []
        max_yr = 0
        for x0, y0, x1, y1, rings, label, yr in precomp:
            if not (y0 - 0.05 <= la <= y1 + 0.05):
                continue
            if not ((x0 - 0.05 <= lo <= x1 + 0.05) or (x0 - 0.05 <= lo + 360 <= x1 + 0.05)):
                continue
            if (sum(1 for rg in rings if point_in_ring(lo, la, rg)) % 2) == 1:
                max_yr = max(max_yr, yr)
                cruises.append(label)
        if cruises:
            d = r.to_dict()
            d["max_cruise_yr"] = max_yr
            d["gmrt_cruises"] = "; ".join(cruises[:3])
            gmrt_hits.append(d)

    hdf = pd.DataFrame(gmrt_hits).sort_values(["max_cruise_yr", "height_1m_m"], ascending=[False, False])
    hdf.to_csv(ROOT_DIR / "stage1_gmrt_intersect.csv", index=False)

    sum_path = ROOT_DIR / "stage1_summary.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    summary["ch1_pre_gmrt_filtered"] = int(len(sub))
    summary["ch1_gmrt_intersect"] = int(len(hdf))
    summary["ch1_gmrt_recent_2022_2026"] = int((hdf["max_cruise_yr"] >= 2022).sum()) if len(hdf) else 0
    summary["gmrt_swath_polygons"] = int(len(precomp))
    summary["gmrt_unique_cruises"] = int(len(unique_cruises))
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Done in {time.time()-t0:.1f}s -> {len(hdf)} candidates inside GMRT swaths (>=2022: {summary['ch1_gmrt_recent_2022_2026']})")


if __name__ == "__main__":
    main()
