"""Documented, reproducible literature/cruise search for all 25 v1 candidates (release v2).

For every candidate the script builds queries from computed inputs only:
  * every GMRT cruise ID whose swath polygon contains the summit or lies within 5 km (audit table),
  * the names of the three nearest SCUFN gazetteer features within 500 km (computed from scufn_gazetteer.json),
  * any extra regional queries listed for that candidate in literature_review.csv (column extra_queries),
and sends each query to Crossref (/works), OpenAlex (/works?search=) and Semantic Scholar (/paper/search). Every request is logged with its
UTC timestamp, HTTP status and total hit count, plus the top-5 titles/DOIs. A request that fails is logged
with status FAILED and is never counted as "no hits".

The script then merges the hand-curated review table literature_review.csv (one row per candidate, with a
source URL or DOI where one exists) which is the only place where human judgement enters the novelty call. It also resolves every DOI
cited in that table through Crossref and records title/journal/year, so that cited references are verified to
exist.

Outputs: literature_search_log.json, literature_search_summary.csv, literature_review_resolved.csv
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from catalog_utils import great_circle_km

ROOT_DIR = Path(__file__).resolve().parent
UA = {"User-Agent": "deep-sea-seamounts-2026/2.0"}


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def crossref(q, s):
    rec = {"engine": "crossref", "query": q, "utc": _now()}
    try:
        r = s.get("https://api.crossref.org/works", params={"query": q, "rows": 5}, headers=UA, timeout=(10, 25))
        rec["http"] = r.status_code
        if r.ok:
            m = r.json()["message"]
            rec["status"] = "OK"
            rec["total"] = int(m.get("total-results", 0))
            rec["top"] = [{"doi": it.get("DOI", ""), "title": (it.get("title") or [""])[0][:200],
                           "year": ((it.get("issued", {}).get("date-parts") or [[None]])[0][0])} for it in m.get("items", [])]
        else:
            rec["status"] = "FAILED"
    except Exception as exc:
        rec.update({"status": "FAILED", "error": str(exc)[:200]})
    return rec


OA_STATE = {"disabled_reason": None}


def openalex(q, s):
    rec = {"engine": "openalex", "query": q, "utc": _now()}
    if OA_STATE["disabled_reason"]:
        rec.update({"status": "FAILED", "error": OA_STATE["disabled_reason"] + " (request not sent)"})
        return rec
    for attempt in range(2):
        try:
            r = s.get("https://api.openalex.org/works", params={"search": q, "per-page": 5}, headers=UA, timeout=(10, 25))
            rec["http"] = r.status_code
            if r.status_code == 429:
                ra = int(r.headers.get("retry-after", "0") or 0)
                if ra > 300:  # daily budget exhausted: stop calling, log every later query as FAILED
                    OA_STATE["disabled_reason"] = f"RATE_LIMITED_DAILY_BUDGET retry-after={ra}s"
                    rec.update({"status": "FAILED", "error": OA_STATE["disabled_reason"]})
                    return rec
                time.sleep(5)
                continue
            if r.ok:
                j = r.json()
                rec["status"] = "OK"
                rec["total"] = int(j.get("meta", {}).get("count", 0))
                rec["top"] = [{"doi": (it.get("doi") or ""), "title": (it.get("title") or "")[:200],
                               "year": it.get("publication_year")} for it in j.get("results", [])]
                return rec
            rec["status"] = "FAILED"
            return rec
        except Exception as exc:
            rec.update({"status": "FAILED", "error": str(exc)[:200]})
    rec.setdefault("status", "FAILED")
    return rec


def semanticscholar(q, s):
    rec = {"engine": "semanticscholar", "query": q, "utc": _now()}
    for attempt in range(3):
        try:
            r = s.get("https://api.semanticscholar.org/graph/v1/paper/search",
                      params={"query": q, "limit": 5, "fields": "title,year,externalIds"}, headers=UA, timeout=(10, 25))
            rec["http"] = r.status_code
            if r.status_code == 429:
                time.sleep(4 * (attempt + 1))
                continue
            if r.ok:
                j = r.json()
                rec["status"] = "OK"
                rec["total"] = int(j.get("total", 0))
                rec["top"] = [{"doi": (it.get("externalIds") or {}).get("DOI", ""), "title": (it.get("title") or "")[:200],
                               "year": it.get("year")} for it in j.get("data", []) or []]
                return rec
            rec["status"] = "FAILED"
            return rec
        except Exception as exc:
            rec.update({"status": "FAILED", "error": str(exc)[:200]})
    rec.setdefault("status", "FAILED")
    return rec


def scufn_named_neighbours(lo, la, k=3, max_km=500.0):
    raw = json.load(open(ROOT_DIR / "data_catalogs/scufn_gazetteer.json"))
    pts = []
    for layer, feats in raw.items():
        for ft in feats:
            g = ft.get("geometry") or {}
            nm = str(ft.get("properties", {}).get("NAME", "")).strip()
            if not nm:
                continue
            co = g.get("coordinates")
            if not co:
                continue
            arr = np.asarray(co, dtype=object)
            flat = []

            def walk(x):
                if isinstance(x, (list, tuple)) and len(x) >= 2 and all(isinstance(v, (int, float)) for v in x[:2]):
                    flat.append((float(x[0]), float(x[1])))
                elif isinstance(x, (list, tuple)):
                    for y in x:
                        walk(y)
            walk(co)
            if not flat:
                continue
            d = min(great_circle_km(lo, la, a, b) for a, b in flat[:: max(1, len(flat) // 200)])
            pts.append((d, nm))
    best = {}
    for d, nm in sorted(pts):
        if d <= max_km and nm not in best:
            best[nm] = d
        if len(best) >= k:
            break
    return best


def resolve_doi(doi, s):
    try:
        r = s.get(f"https://api.crossref.org/works/{doi}", headers=UA, timeout=(10, 25))
        if r.ok:
            m = r.json()["message"]
            return {"doi_status": "RESOLVED", "doi_title": (m.get("title") or [""])[0],
                    "doi_journal": (m.get("container-title") or [""])[0],
                    "doi_year": ((m.get("issued", {}).get("date-parts") or [[None]])[0][0])}
        return {"doi_status": f"HTTP_{r.status_code}"}
    except Exception as exc:
        return {"doi_status": f"FAILED:{str(exc)[:80]}"}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolve-only", action="store_true",
                    help="keep the existing query log; only re-resolve the DOIs cited in literature_review.csv")
    args = ap.parse_args()
    s = requests.Session()
    if not args.resolve_only:
        run_queries(s)
    resolve_review(s)


def run_queries(s):
    aud = pd.read_csv(ROOT_DIR / "audit_all25.csv")
    extra = pd.read_csv(ROOT_DIR / "literature_review.csv").set_index("v1_rank")["extra_queries"].fillna("").to_dict()
    log, summ = [], []
    cr_cache, oa_cache, s2_cache = {}, {}, {}
    for _, r in aud.sort_values("v1_rank").iterrows():
        cruises = set()
        for col in ("peak_gmrt_cruises", "near5km_gmrt_cruises"):
            v = str(r.get(col, "NONE"))
            if v and v != "NONE" and v != "nan":
                for part in v.split(";"):
                    cid = part.split("(")[0].strip()
                    if cid:
                        cruises.add(cid)
        neigh = scufn_named_neighbours(float(r["peak_lon"]), float(r["peak_lat"]))
        queries = ([f"{c} cruise seamount" for c in sorted(cruises)] + [f"{n} seamount" for n in neigh]
                   + [q.strip() for q in str(extra.get(int(r["v1_rank"]), "")).split(";") if q.strip()])
        n_ok = n_fail = 0
        for q in queries:
            for eng, fn, cache in (("crossref", crossref, cr_cache), ("openalex", openalex, oa_cache),
                                   ("semanticscholar", semanticscholar, s2_cache)):
                if q not in cache:
                    cache[q] = fn(q, s)
                    time.sleep(0.3)
                    if cache[q]["status"] != "OK" and "request not sent" not in str(cache[q].get("error", "")) and "DAILY_BUDGET" not in str(cache[q].get("error", "")):  # one delayed retry
                        time.sleep(10)
                        cache[q] = fn(q, s)
                print(f"    [{eng}] {cache[q]['status']} {cache[q].get('total', '')} :: {q}", flush=True)
                rec = dict(cache[q])
                rec["v1_rank"] = int(r["v1_rank"])
                log.append(rec)
                if rec["status"] == "OK":
                    n_ok += 1
                else:
                    n_fail += 1
        summ.append({"v1_rank": int(r["v1_rank"]), "candidate_id": r["candidate_id"],
                     "cruise_ids": ";".join(sorted(cruises)) or "NONE",
                     "scufn_neighbours_500km": "; ".join(f"{k} ({v:.0f} km)" for k, v in neigh.items()) or "NONE",
                     "queries": " | ".join(queries), "n_queries": len(queries) * 3, "n_ok": n_ok, "n_failed": n_fail})
        print(f"#{int(r['v1_rank'])}: {len(queries)} queries x3 engines, ok={n_ok} failed={n_fail}", flush=True)
    (ROOT_DIR / "literature_search_log.json").write_text(json.dumps(log, indent=1))
    pd.DataFrame(summ).to_csv(ROOT_DIR / "literature_search_summary.csv", index=False)


def resolve_review(s):
    rev = pd.read_csv(ROOT_DIR / "literature_review.csv")
    out = []
    doi_cache = {}
    for _, rr in rev.iterrows():
        d = rr.to_dict()
        dois = [x.strip() for x in str(rr.get("dois", "")).split(";") if x.strip() and x.strip() != "nan"]
        res = []
        for doi in dois:
            if doi not in doi_cache:
                doi_cache[doi] = resolve_doi(doi, s)
                time.sleep(0.2)
            m = doi_cache[doi]
            res.append(f"{doi} [{m.get('doi_status')}] {m.get('doi_title', '')[:90]} ({m.get('doi_journal', '')}, {m.get('doi_year', '')})")
        d["dois_resolved"] = " | ".join(res)
        d["n_dois"] = len(dois)
        d["n_dois_resolved"] = sum(1 for doi in dois if doi_cache[doi].get("doi_status") == "RESOLVED")
        out.append(d)
    pd.DataFrame(out).to_csv(ROOT_DIR / "literature_review_resolved.csv", index=False)
    print("DOIs:", {k: v.get("doi_status") for k, v in doi_cache.items()})


if __name__ == "__main__":
    main()
