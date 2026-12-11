"""Download public global bathymetry, gravity, GMRT swath, and 5 seamount catalogs."""

from pathlib import Path
import json
import zipfile
import requests

ROOT_DIR = Path(__file__).resolve().parent
DATA_GRIDS = ROOT_DIR / "data_grids"
DATA_CATALOGS = ROOT_DIR / "data_catalogs"


def download_file(url, dest, timeout=120):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Exists: {dest.relative_to(ROOT_DIR)}")
        return
    print(f"Downloading {url} -> {dest.relative_to(ROOT_DIR)}...")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"  Saved {dest.stat().st_size / 1e6:.2f} MB")


def download_scufn(dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10000:
        print(f"Exists: {dest.relative_to(ROOT_DIR)}")
        return
    base = "https://services2.arcgis.com/C8EMgrsFcRFL6LrL/arcgis/rest/services/Undersea_Features/FeatureServer"
    meta = requests.get(f"{base}?f=json", timeout=30).json()
    all_scufn = {}
    for lyr in meta.get("layers", []):
        lid, lname = lyr["id"], lyr["name"]
        feats = []
        offset = 0
        while True:
            params = {
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "resultOffset": offset,
                "resultRecordCount": 2000,
                "f": "geojson",
            }
            resp = requests.get(f"{base}/{lid}/query", params=params, timeout=60).json()
            batch = resp.get("features", [])
            if not batch:
                break
            feats.extend(batch)
            if len(batch) < 2000:
                break
            offset += 2000
        all_scufn[lname] = feats
        print(f"  SCUFN layer {lname}: {len(feats)} features")
    dest.write_text(json.dumps(all_scufn), encoding="utf-8")


def main():
    # 1. Scripps 1-arcmin / 15-arcsec reference grids
    download_file("https://topex.ucsd.edu/pub/global_topo_1min/topo_27.1.nc", DATA_GRIDS / "topo_27.1.nc", timeout=300)
    download_file("https://topex.ucsd.edu/pub/global_grav_1min/curv_34.1.nc", DATA_GRIDS / "curv_34.1.nc", timeout=300)
    download_file("https://topex.ucsd.edu/pub/srtm15_plus/SID_V2.7.nc", DATA_GRIDS / "SID_V2.7.nc", timeout=300)

    # 2. Gevorgian et al. (2023)
    gev_zip = DATA_CATALOGS / "SIO_Seamounts.zip"
    download_file("https://zenodo.org/api/records/7718512/files/SIO_Seamounts.zip/content", gev_zip)
    if not (DATA_CATALOGS / "gevorgian2023/SIO_Seamounts").exists():
        with zipfile.ZipFile(gev_zip) as zf:
            zf.extractall(DATA_CATALOGS / "gevorgian2023")

    # 3. Kim & Wessel (2011)
    download_file("https://www.soest.hawaii.edu/PT/SMTS/kwsmts/KWSMTSv01.txt", DATA_CATALOGS / "KWSMTSv01.txt")

    # 4. GEBCO SCUFN Gazetteer
    download_scufn(DATA_CATALOGS / "scufn_gazetteer.json")

    # 5. GMRT Swath Polygons + Contributed Grids Metadata
    gmrt_zip = DATA_CATALOGS / "gmrt_swath_polygons.zip"
    download_file("https://www.gmrt.org/shapefiles/gmrt_swath_polygons.zip", gmrt_zip)
    if not (DATA_CATALOGS / "gmrt_swaths/gmrt_swath_polygons.shp").exists():
        with zipfile.ZipFile(gmrt_zip) as zf:
            zf.extractall(DATA_CATALOGS / "gmrt_swaths")
    download_file("https://www.gmrt.org/services/GmrtGrids.php", DATA_CATALOGS / "gmrt_contributed_grids.json")

    # 6. Yesson et al. (2020 V2 Peaks + Base Polygons, and Yesson et al. 2011 Seamounts + Knolls)
    y20_zip = DATA_CATALOGS / "yesson/YessonEtAl2019-Seamounts-V2.zip"
    y20_pk = DATA_CATALOGS / "yesson/v2/YessonEtAl2019-Seamounts-V2.shp"
    y20_bs = DATA_CATALOGS / "yesson/v2/YessonEtAl2019-SeamountBases-V2.shp"
    download_file("https://download.pangaea.de/dataset/921688/files/YessonEtAl2019-Seamounts-V2.zip", y20_zip)
    if not (y20_pk.exists() and y20_bs.exists()):
        with zipfile.ZipFile(y20_zip) as zf:
            zf.extractall(DATA_CATALOGS / "yesson/v2")
    download_file("https://doi.pangaea.de/10.1594/PANGAEA.757562?format=textfile", DATA_CATALOGS / "yesson/yesson2011_seamounts.tsv")
    download_file("https://doi.pangaea.de/10.1594/PANGAEA.757561?format=textfile", DATA_CATALOGS / "yesson/yesson2011_knolls.tsv")

    print("All public reference grids and global catalogs ready.")


if __name__ == "__main__":
    main()
