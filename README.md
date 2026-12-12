# An uncataloged ~1.1–1.4 km seamount off West Antarctica in public bathymetry grids (release v2)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25105098.svg)](https://doi.org/10.5281/zenodo.25105098)

This repository audits a global search for deep-sea seamounts at least 1,000 m tall that are visible in public bathymetry (GEBCO 2026 at 15″, GMRT multibeam) and satellite gravity (Scripps `curv_34.1` vertical gravity gradient) but are not listed in five global seamount catalogs or the GEBCO SCUFN gazetteer. Release v2 re-examines the 25 candidates of release v1 after six rounds of independent referee review and keeps only what survives. One edifice is supported by ship multibeam soundings: that is the result of this release. Five more are plausible but rest partly on GEBCO cells that no sounding available to us confirms; they are listed as a secondary table. The 2 tallest v1 candidates (#1, #3) are cataloged knolls.

## Summary

**#2 (71.227°S, 130.285°W), the robust result.** A compact, isolated edifice with its summit at 2595 m depth. Ship multibeam (NBP1210) covers 95% of the r ≤ 5 km core. Closed-contour relief within 15 km: 1139 m in GEBCO 2026 and, from GMRT soundings alone, 660 / 1180 / 1308 m when unsounded holes up to 0 / 0.25 / 0.5 km from a sounding are filled (the tier uses 0.25 km; unfilled, the region opens at an unsounded cell, not at the 15 km boundary). GEBCO height 1164 m, GMRT height 1392 m (median background). Summit gravity 22.1 E (SNR 3.16). No catalog entry within 25 km (nearest Y11 knoll 35.7 km; nearest GEBCO undersea feature name (SCUFN) 173 km, or 351 km counting seamount-type names only), no SCAR or New Zealand gazetteer name within 50 km, and no publication describing it was found (the surrounding province is described in the literature: status PROVINCE_CONTEXT). It is a feature of existing public grids (it is in GEBCO 2022 at the same height), not new data.

**Secondary: 5 plausible uncataloged candidates**, ordered by how much of their ≥ 1 km closure is backed by multibeam. They are not claimed as seamounts ≥ 1 km tall: their heights are model estimates.

| v1 # | Summit | Closed relief ≤ 15 km, GEBCO 2026 (m) | TID = 11 cells only (m) | GMRT, holes ≤ 0.25 km filled (m) | Summit VGG (E / SNR) | Support and caveats |
|---|---|---|---|---|---|---|
| 14 | 27.698°N, 176.148°E | 1142 | 948 | 997 | 11.8 / 2.89 | GMRT-imaged summit (MGL1004); near ROBUST |
| 22 | 35.840°S, 156.115°W | 1022 | 1022 | 897 | 6.7 / 1.83 | GMRT-imaged summit (MGLN13MV); summit probably in outer beams (MGLN13MV track 12.0 km away); closure within 50 m of 1,000 m; weak summit gravity |
| 5 | 15.710°S, 170.044°W | 1158 | 1145 | 403 | 13.9 / 3.16 | GMRT-imaged summit (KM0703); summit 0.59 km from a GMRT gap |
| 10 | 55.331°S, 132.198°E | 1132 | 1120 | — | 15.7 / 2.78 | GEBCO TID = 11 corridor closes ≥ 1 km (IBCSO source MR12_05_Leg2); no GMRT data within 5 km |
| 11 | 15.094°N, 177.344°E | 1007 | 376 | — | 16.5 / 3.45 | ≥ 1 km closure rests on predicted/interpolated cells (TID = 11 closes 376 m); nearest GMRT data 29 km away; closure within 50 m of 1,000 m |

### All groups

- **Uncataloged, robust (1):** #2. Summit imaged in GMRT multibeam (≥50% of the r ≤ 5 km core, nearest sounding ≤ 0.25 km), GMRT relief ≥ 1000 m against a median background, either a named ship swath at the summit or summit gravity support, and GMRT data alone close ≥ 1000 m of relief within 15 km of the summit (holes up to 0.25 km from a sounding filled). No Y11 knoll or other catalog entry lies on the same edifice.
- **Uncataloged, plausible (5):** #5, #10, #11, #14, #22. Closed-contour relief ≥ 1000 m within 15 km in GEBCO 2026, and either a GMRT-imaged summit or a GEBCO TID = 11 summit corridor with summit gravity support, but GMRT data do not close 1000 m. Closed relief, all GEBCO 2026 cells / TID = 11 cells only / GMRT with holes ≤ 0.25 km filled: #5 1158 / 1145 / 403 m, #10 1132 / 1120 / — m, #11 1007 / 376 / — m, #14 1142 / 948 / 997 m, #22 1022 / 1022 / 897 m. Where TID = 11 cells close ≥ 1000 m but GMRT data do not (#5, #10, #22), the closure rests on GEBCO cells flagged as multibeam that no sounding available to us confirms; elsewhere it rests partly on gravity-predicted or interpolated cells. Their heights are model estimates.
- **Uncataloged, weak (6):** #4, #6, #7, #13, #15, #19. Of these, #4, #6, #13, #15, #19 close ≥ 1000 m only if the closing contour may reach 40 km, i.e. they are ~792–993 m summits on wider massifs or ridges, not ≥ 1 km edifices (other reasons in the table and in `REPORT_DEEP_SEA.md`).
- **Previously mapped in a published regional survey (1):** #9 (MH370 search area; Picard et al. 2018).
- **Cataloged Yesson et al. (2011) knoll, revised (10):** #1, #3, #12, #16, #17, #18, #20, #21, #23, #25. Of the Y11 knolls (any height) within 25 km (every one is tested) at least one lies on this edifice in GEBCO 2026 or GEBCO 2022: climbing from the highest cell within 1.5 km of the knoll's catalog position reaches the summit, or a local high less than 100 m above its saddle with the summit (`closure_v2.py`). These are height revisions of listed sub-1,000 m knolls; for #12 the knoll is also mislocated (it is the pre-multibeam image of the edifice and is a separate high only in GEBCO 2022). They are not new seamounts.
- **How the knoll test is decided.** A Y11 knoll counts as this edifice if it is on it in GEBCO 2026 or in GEBCO 2022 (the catalog was built on older grids; this is the conservative choice). The two grids disagree for #12, #23, #24: #12 0 m (2026) vs 284 m (2022); #23 300 m (2026) vs 0 m (2022); #24 62 m (2026) vs 120 m (2022), so their cataloged-knoll call rests on one grid only (#23, like #12, looks like a cataloged knoll relocated onto a new multibeam summit). Lowest knoll relief within 50 m of the 100 m threshold, or a class that changes with how the knoll is located (highest cell within 1.5 km of the catalog position vs the single nearest cell): #4 139 / 140 m [nearest cell 139 / 93 m] (UNCATALOGED_WEAK); #15 105 / 104 m [nearest cell 105 / 104 m] (UNCATALOGED_WEAK); #24 62 / 120 m [nearest cell 62 / 120 m] (EXCLUDED_SATELLITE_OF_NAMED_SEAMOUNT).
- **An alternative reading of the cataloged-knoll group.** For #1, #3, #12, #17, #18, #23, #25 the summit is ≥ 500 m shallower than the nearest knoll's catalog depth (#1 1383 m, #3 928 m, #12 654 m, #17 557 m, #18 588 m, #23 897 m, #25 955 m), so the catalog may have recorded a flank feature of an edifice that is itself unlisted. We count them as revisions of the listed knoll, which is the conservative reading.
- **Flags.** GMRT summit within 1 km of an unsounded cell (swath edge or gap; outer-beam soundings are noisier, and a swath edge can create a false summit): #4, #5, #6, #16, #17, #21. GEBCO 2026 closed relief within 50 m of 1000 m: #8, #9, #11, #15, #20, #22, #25; GMRT closure (the ROBUST measure) within 50 m of it: #9, #14. GMRT-imaged, with GMRT closure less than 100 m short of the ROBUST bar: #9, #14. Summit inside a named swath but more than 5 km from that cruise's R2R generalized track, so probably in its outer beams (not caught by the 1 km gap flag): #22.
- **Heights are uncertain for every candidate.** Stage-2 GEBCO heights have a benchmark MAE of 44–225 m across four random draws of 20 benchmarks (132 m for the seed-42 draw; Controls), and closed relief changes by tens of metres between grids and closure radii. All 25 candidates were selected because they cleared a 1,000 m gate, so their measured heights are biased upward (selection at a threshold): a feature that cleared it by a few tens of metres is as likely to be just under 1 km as over it.
- **Excluded (2):** #8 (published: 8°20′N seamount chain) and #24 (satellite cone on the apron of De Krafft Seamount).

**These are not new-data discoveries.** 19 of the 25 candidates already appear in GEBCO 2022 at the same summit height (|Δ| < 150 m): #1, #2, #3, #5, #6, #8, #9, #10, #11, #13, #14, #16, #17, #18, #19, #20, #21, #22, #24. They are features of existing public grids that the global seamount catalogs do not list. No summit caldera is resolved in any candidate at GEBCO's ~450 m resolution (0/25).

![Figure 1](fig1_catalog_v2.png)

## All candidates

| v1 # | ID | Summit | Release group | Evidence | GEBCO H (m) | GMRT H, median bg (m) | GMRT core | Closed relief ≤ 15 km, all / TID11 / GMRT (m) | Summit VGG (E / SNR) | Δ vs GEBCO 2022 (m) | Nearest Y11 knoll | Y11 knolls ≤ 25 km: lowest relief above saddle, 2026 / 2022 (m) | Literature |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | DS26-SMT-71.2S-130.3W | 71.227°S, 130.285°W | UNCATALOGED_ROBUST | ROBUST | 1164 | 1392 | 95% | 1139 / 1086 / 1180 | 22.1 / 3.16 | +70 | 35.7 km (465 m) | none | PROVINCE_CONTEXT |
| 5 | DS26-SMT-15.7S-170.0W | 15.710°S, 170.044°W | UNCATALOGED_PLAUSIBLE | PLAUSIBLE | 1186 | 1310 | 60% | 1158 / 1145 / 403 | 13.9 / 3.16 | -3 | 89.9 km (457 m) | none | NONE_FOUND |
| 10 | DS26-SMT-55.3S-132.2E | 55.331°S, 132.198°E | UNCATALOGED_PLAUSIBLE | PLAUSIBLE | 1145 | — | 0% | 1132 / 1120 / — | 15.7 / 2.78 | +3 | 33.7 km (979 m) | none | NONE_FOUND |
| 11 | DS26-SMT-15.1N-177.3E | 15.094°N, 177.344°E | UNCATALOGED_PLAUSIBLE | PLAUSIBLE | 1111 | — | 0% | 1007 / 376 / — | 16.5 / 3.45 | -22 | 87.8 km (553 m) | none | NONE_FOUND |
| 14 | DS26-SMT-27.7N-176.1E | 27.698°N, 176.148°E | UNCATALOGED_PLAUSIBLE | PLAUSIBLE | 1263 | 1300 | 96% | 1142 / 948 / 997 | 11.8 / 2.89 | +49 | 26.5 km (595 m) | none | NONE_FOUND |
| 22 | DS26-SMT-35.8S-156.1W | 35.840°S, 156.115°W | UNCATALOGED_PLAUSIBLE | PLAUSIBLE | 1100 | 1125 | 95% | 1022 / 1022 / 897 | 6.7 / 1.83 | +53 | 78.3 km (407 m) | none | NONE_FOUND |
| 4 | DS26-SMT-31.4N-053.7W | 31.448°N, 53.723°W | UNCATALOGED_WEAK | WEAK | 1136 | 1209 | 79% | 792 / 792 / 68 | 20.4 / 3.11 | +237 | 10.3 km (469 m) | 1: 139 / 140 | NONE_FOUND |
| 6 | DS26-SMT-56.4S-171.6E | 56.373°S, 171.602°E | UNCATALOGED_WEAK | WEAK | 1102 | 1145 | 76% | 863 / 333 / 137 | 14.2 / 2.90 | +12 | 6.9 km (320 m) | 1: 360 / 365 | NONE_FOUND |
| 7 | DS26-SMT-11.3S-080.7E | 11.298°S, 80.660°E | UNCATALOGED_WEAK | WEAK | 1096 | — | 0% | 948 / 801 / — | 14.7 / 3.54 | +857 | 45.2 km (334 m) | none | NONE_FOUND |
| 13 | DS26-SMT-28.4S-162.4W | 28.444°S, 162.381°W | UNCATALOGED_WEAK | WEAK | 1130 | — | 0% | 834 / 187 / — | 21.9 / 4.34 | -17 | 18.7 km (859 m) | 2: 713 / 605 | NONE_FOUND |
| 15 | DS26-SMT-19.6S-161.4W | 19.615°S, 161.369°W | UNCATALOGED_WEAK | WEAK | 1516 | — | 0% | 993 / 414 / — | 20.0 / 3.25 | +834 | 11.5 km (899 m) | 2: 105 / 104 | NONE_FOUND |
| 19 | DS26-SMT-42.1N-032.0W | 42.085°N, 32.010°W | UNCATALOGED_WEAK | WEAK | 1196 | 1106 | 83% | 909 / 731 / 751 | 21.9 / 1.59 | -37 | 21.2 km (406 m) | 1: 257 / 356 | NONE_FOUND |
| 9 | DS26-SMT-36.1S-090.3E | 36.144°S, 90.306°E | PREVIOUSLY_MAPPED_REGIONAL_SURVEY | PLAUSIBLE | 1154 | 1200 | 100% | 1000 / 943 / 975 | 29.4 / 4.27 | -3 | 85.0 km (369 m) | none | REGIONALLY_MAPPED_PUBLISHED_SURVEY |
| 1 | DS26-SMT-29.8N-055.1W | 29.802°N, 55.106°W | CATALOGED_KNOLL_REVISION | ROBUST | 1919 | 1950 | 100% | 1463 / 1463 / 1566 | 25.1 / 2.75 | -22 | 6.2 km (558 m) | 6: 0 / 0 | NONE_FOUND |
| 3 | DS26-SMT-20.1S-152.6W | 20.135°S, 152.615°W | CATALOGED_KNOLL_REVISION | PLAUSIBLE | 1735 | — | 0% | 1493 / 969 / — | 32.3 / 4.41 | -52 | 2.5 km (628 m) | 3: 0 / 0 | NONE_FOUND |
| 12 | DS26-SMT-20.5S-159.7W | 20.548°S, 159.744°W | CATALOGED_KNOLL_REVISION | PLAUSIBLE | 1232 | — | 0% | 1149 / 977 / — | 15.2 / 2.97 | +1104 | 8.9 km (621 m) | 2: 0 / 284 | NONE_FOUND |
| 16 | DS26-SMT-30.7S-107.8E | 30.665°S, 107.835°E | CATALOGED_KNOLL_REVISION | PLAUSIBLE | 1133 | 1310 | 60% | 1114 / 0 / 34 | 12.9 / 2.62 | +100 | 1.9 km (994 m) | 1: 0 / 0 | NONE_FOUND |
| 17 | DS26-SMT-28.1N-154.7E | 28.123°N, 154.673°E | CATALOGED_KNOLL_REVISION | PLAUSIBLE | 1036 | 1171 | 94% | 1075 / 1075 / 592 | 8.2 / 1.57 | +9 | 3.4 km (523 m) | 1: 0 / 0 | NATIONAL_DATA_UNCHECKED |
| 18 | DS26-SMT-20.3S-160.7W | 20.277°S, 160.723°W | CATALOGED_KNOLL_REVISION | PLAUSIBLE | 1145 | 1186 | 73% | 1079 / 72 / 129 | 6.4 / 1.66 | -33 | 4.4 km (441 m) | 1: 0 / 0 | NONE_FOUND |
| 20 | DS26-SMT-42.1N-141.4W | 42.123°N, 141.402°W | CATALOGED_KNOLL_REVISION | PLAUSIBLE | 1068 | — | 0% | 1017 / 999 / — | 14.0 / 3.68 | -6 | 3.3 km (565 m) | 4: 8 / 0 | NONE_FOUND |
| 21 | DS26-SMT-25.8N-178.3W | 25.794°N, 178.269°W | CATALOGED_KNOLL_REVISION | PLAUSIBLE | 1120 | 1036 | 39% | 1066 / 481 / 0 | 12.1 / 3.60 | -128 | 0.7 km (981 m) | 3: 0 / 0 | NONE_FOUND |
| 23 | DS26-SMT-20.7S-081.8E | 20.731°S, 81.752°E | CATALOGED_KNOLL_REVISION | WEAK | 1346 | — | 0% | 1146 / 501 / — | 16.5 / 1.99 | +961 | 6.6 km (457 m) | 1: 300 / 0 | NONE_FOUND |
| 25 | DS26-SMT-11.2S-103.0W | 11.215°S, 102.960°W | CATALOGED_KNOLL_REVISION | PLAUSIBLE | 1221 | — | 0% | 1015 / 152 / — | 19.4 / 2.13 | +860 | 2.2 km (351 m) | 1: 0 / 0 | NONE_FOUND |
| 8 | DS26-SMT-08.4N-105.7W | 8.377°N, 105.744°W | EXCLUDED_PUBLISHED_EDIFICE | ROBUST | 1084 | 1147 | 100% | 1040 / 1040 / 1119 | 20.2 / 2.76 | +88 | 0.3 km (858 m) | 4: 0 / 0 | PUBLISHED_EDIFICE |
| 24 | DS26-SMT-13.7N-156.2W | 13.744°N, 156.160°W | EXCLUDED_SATELLITE_OF_NAMED_SEAMOUNT | ROBUST | 1270 | 1414 | 100% | 1146 / 1044 / 1233 | 6.4 / 1.75 | -69 | 2.5 km (600 m) | 2: 62 / 120 | SATELLITE_OF_NAMED_SEAMOUNT |

Columns: GEBCO H = GEBCO 2026 summit minus robust 28–55 km annulus background; GMRT H = GMRT topo-mask summit minus the **median** of the r_base–22 km annulus (v1 used the 35th percentile, which gave 1154–2030 m for the GMRT-imaged summits versus 1106–1950 m with the median); Summit VGG = bilinear `curv_34.1` value at the GEBCO summit and its SNR against the 28–55 km annulus; Δ vs GEBCO 2022 = 2026 summit minus the 2022 maximum within 6 km; Closed relief = the summit's relief above its exact spill level, the highest level at which its connected region reaches the r = 15 km boundary, a no-data cell or a taller summit (priority flood, no contour stepping), from all GEBCO 2026 cells / from GEBCO TID = 11 cells only / from GMRT topo-mask data only, with unsounded holes up to 0.25 km from a sounding filled (0 and 0.5 km values in `closure_v2.csv` and the report); Y11 knolls ≤ 25 km = the number of Yesson et al. (2011) knolls of any height within 25 km, and the lowest relief of any of them above its saddle with the candidate summit (0 = the climb from the knoll reaches the summit; < 100 m = on this edifice). GMRT data are ship multibeam swaths where a named swath covers the summit; elsewhere (#9, #19) they are contributed grids, not raw soundings. Where GMRT covers only part of the annulus its median background comes from the covered cells, so GMRT H can differ from GEBCO H by a few hundred metres; GEBCO H and closed relief are the headline heights.

## What changed from v1

Referee round 1:

- #8 removed: it lies on the published 8°20′N near-axis seamount chain. #24 removed: satellite cone of De Krafft Seamount.
- The word "discovery" is no longer used.
- Relocation test applied to every candidate with |Δ vs GEBCO 2022| ≥ 200 m: #4 → NEW_SHARPENED_SUMMIT_DISTINCT_KNOLL; #7 → AMBIGUOUS_SHIFT_NO_KNOLL; #15 → AMBIGUOUS_UNSOUNDED_OFFSET; #12 → RELOCATED_PRE_MB_KNOLL; #23 → AMBIGUOUS_UNSOUNDED_OFFSET; #25 → AMBIGUOUS_UNSOUNDED_OFFSET.
- Gravity: v1's gate (≥ 10 E within an **8 km** radius, not 3 km as v1's README said) is unchanged in Stage 2, but summit-node VGG and SNR are now reported and used for tiering. Candidates without summit gravity support (< 10 E or SNR < 2.0): #17, #18, #19, #22, #23, #24.
- Extra controls (below); README and report generated from code; `verify_release.py` recomputes from raw data.

Referee round 2:

- Novelty now uses a knoll-on-edifice (saddle) test instead of a pure distance rule: no catalog entry within 25 km (#2, #5, #7, #9, #10, #11, #14, #22); nearest Y11 knoll on this edifice (#1, #3, #8, #12, #16, #17, #18, #20, #21, #24, #25); nearest Y11 knoll a separate high (#4, #6, #13, #15, #19, #23). Moved from uncataloged to cataloged-knoll revisions: #1, #12, #25.
- Closed-contour relief is computed from all cells and from multibeam only; ROBUST then required ≥ 1000 m of multibeam-only closure and PLAUSIBLE ≥ 1000 m with all cells. Moved to PLAUSIBLE: #6, #14; to WEAK: #7.
- Bathymetry sources traced where public metadata allow (`provenance_v2.py`: IBCSO v2 source IDs, EMODnet source references, R2R tracks) and two more gazetteers checked (`gazetteer_v2.py`: SCAR Composite Gazetteer of Antarctica, New Zealand Gazetteer).
- The controls text now states what the specificity sweeps can and cannot show (below); false statements about TID codes, gate counts and the literature log were corrected.

Referee round 3:

- ROBUST now requires ≥ 1000 m of closure from GMRT ship soundings alone (holes ≤ 0.5 km filled), because a GEBCO TID = 11 flag does not prove a sounding at that cell. Moved from ROBUST to PLAUSIBLE: #4, #5, #22.
- New disclosures: the GMRT swath-edge flag, closures near the threshold, the GEBCO 2022 vs 2026 sensitivity of the knoll test, an alternative reading of the cataloged-knoll group, and which catalogs and gazetteers were and were not checked. The title's height range is computed from the uncataloged set. Release files renamed from "discoveries" to "candidates".

Referee round 4:

- Closed-contour relief is now edifice-scale: the closing region must stay within r = 15 km of the summit (it could reach 40 km before, which let a summit borrow relief from a wider massif or ridge). It is computed exactly (priority flood) instead of in 10 m steps, which had rounded relief up. Moved from PLAUSIBLE to WEAK: #4, #6, #13, #19.
- Every Y11 knoll within 25 km is tested, not only the nearest; novelty classes changed for no candidate. Knoll reliefs are exact, so a class that flips between GEBCO 2022 and 2026 was stated as such (#4, #12, #23, #24).
- GMRT closure is reported for hole-fill radii 0 / 0.25 / 0.5 km, and the ROBUST tier uses 0.25 km.
- The GMRT audit window is now isotropic (longitude half-width scaled by 1/cos latitude); `verify_release.py` checks every flag; stale v1 labels were removed from `candidates_v1_input.csv`; the height caveat covers every candidate and states the selection bias at the 1,000 m gate.

Referee round 5:

- GMRT closure is computed at full GMRT resolution (it was computed on a 4x-subsampled grid, which could step over unsounded holes). Evidence tiers changed for #17 (ROBUST → PLAUSIBLE).
- Knolls are located at the highest cell within 1.5 km of the catalog position (the single-nearest-cell variant is reported as a sensitivity check), and a knoll on this edifice in either GEBCO 2022 or 2026 makes it a cataloged knoll. Moved to cataloged-knoll revisions: #23.
- New flags: GMRT closure near the threshold, knoll-localization sensitivity. Text corrections (counts computed, the e2e mirror's omissions stated, class-A scope), the MGL2406 DOI, R2R tracks for #11, and the American Samoa EEZ caveat for #5.

Referee round 6 (final; every number was reproduced independently and no group changed):

- The written novelty rule now matches the code (a knoll on the edifice in GEBCO 2026 or 2022). The headline is #2 alone; the plausible candidates moved to a secondary table ordered by multibeam support. #22's likely outer-beam position is disclosed, and the open items are listed under Limitations.

## Controls

Stage 2 (`analyze_candidate`) on Gevorgian et al. (2023) multibeam benchmarks: development set (13 hand-picked, used while tuning) 10/13; random set (seed 42) 12/20 (height MAE 132 m, RMSE 192 m). Seed 42 was a favourable draw: re-drawing the 20 with seeds 101, 202 and 303 gives 7/20, 6/20 and 4/20 (MAE 96, 44 and 225 m), and the 30 new benchmarks below give 12/30, so Stage-2 recall pooled over the draws other than seed 42 is about 32% (29/90). Edge-case calderas/ridges passing: 0/4. Targeted negatives passing: 0/16, but several of these were added during tuning (they fail 2–13 of the correlated Stage-2 gates each, some at thin margins), so they are in-sample.

Release-v2 out-of-sample tests (`controls_v2.py`, none used for tuning):

- **End-to-end recall.** 50 held-out benchmarks (the 20 random ones plus 30 new, seed 2026) pushed through a mirror of the Channel-1 Stage-1 morphology and strata gates (it omits the catalog exclusions, the SCUFN-polygon exclusion and the 15 km seed de-duplication, which a cataloged benchmark would fail by construction) and then Stage 2: Stage-1 seeded 40/50, end-to-end 22/50 (Wilson 95% CI 31%–58%; 11/20 from the favourable seed-42 group and 11/30 = 37% from the new 30); Stage-2 fetch failures 0; height error of end-to-end passes: median -8 m, MAE 184 m (largest overestimate +1382 m). Over the whole pool of 667 benchmarks ≥ 1,000 m tall with base ≤ −2,000 m, Stage 1 seeds 513. The pipeline is conservative: it misses many real seamounts.
- **Corridor-matched false-positive sweep.** 100 random deep-water points on GEBCO 2026 TID = 11 cells, ≥ 25 km from every catalog entry and ≥ 50 km from every candidate (0 fetch failures): 0/100 produced a catalog-clear Stage-2 pass (Wilson 95% CI 0.0%–3.7%). But 100/100 of these points never reach the 1000 m Stage-2 height gate (Stage-2 height: median 92 m, maximum 922 m): the sweep never presents the pipeline with a ~1 km high. It is a sanity check that flat multibeam terrain and its artefacts (swath edges, spikes, seams) do not pass, not a false-positive rate.
- **Held-out structural distractors.** 60 random points on SCUFN fracture-zone, ridge, escarpment, trough, spur and trench lines, ≥ 15 km from any Gevorgian or Kim–Wessel seamount (0 fetch failures): 0/60 passed Stage 2 (Wilson 95% CI 0.0%–6.0%). Only 9/60 reached ≥ 1000 m; every point failed at least 4 gates.

**No false-positive rate is claimed.** Neither sweep draws hard negatives from the Stage-1 seed population, so neither bounds how many of the 836 Stage-2 seeds could pass wrongly: taken at face value, the corridor sweep's Wilson upper bound (3.7% per seed) would allow about 31, more than the 25 candidates. The evidence that individual candidates are real edifices is per candidate (multibeam, closure, gravity, below), not statistical.

![Figure 2](fig2_controls_v2.png)

## Seed sensitivity

A self-audit of our releases for random numbers reported as data ([agent-science-rng-self-audit](https://github.com/rpinho/agent-science-rng-self-audit)) re-ran the random steps here with three new seeds. The headline seamount comes from public grids with no random step. The null controls do not change at the seeds tested: the corridor sweep stays at 0 passes (0/30 at seeds 101, 202 and 303, 0/100 at seed 404) and so does the structural sweep (0/30 at each, 0/60 at seed 404). The benchmark recall was not: the seed-42 draw of 20 gave 12/20, other seeds give 4–7/20, and the text above now says so (2026-12-12).

## Caveats

- GEBCO TID = 11 marks a grid cell as multibeam-derived; it does not prove a sounding at the summit (summit in a GMRT gap > 0.25 km despite partial coverage: #21).
- 10 candidates have no GMRT data within 5 km of the summit (#10, #11, #7, #13, #15, #3, #12, #20, #23, #25). Their corridors are in GEBCO but their source cruises are not in GMRT, so they have not been quality-checked there. Summit TID history 2022 → 2024 → 2026: #10: 11→11→11; #11: 11→11→11; #7: 40→11→11; #13: 11→11→11; #15: 40→40→11; #3: 11→11→11; #12: 40→40→11; #20: 40→40→11; #23: 40→11→11; #25: 40→11→11 (11 = multibeam, 40 = predicted from satellite gravity; GEBCO TID codes).
- Bathymetry sources traced from public metadata (`provenance_v2.csv`; for R2R, the distance from the summit to the cruise's generalized track, which is only suggestive of the source when it is within a swath half-width of a few km): #2: IBCSO v2 source 11114 = NBP1210.xyz (100% of the summit window); #6: IBCSO v2 source 10921 = NBP0701.xyz (65% of the summit window), IBCSO v2 source 11195 = nz_subantarctic_mbes.xyz (35% of the summit window); #10: IBCSO v2 source 10999 = MR12_05_Leg2.xyz (100% of the summit window); #11: KM1206A track 3.3 km away, KM1209 track 3.2 km away, KM1224 track 3.2 km away; #12: NA176 track 12.0 km away; #13: RR1816 track 3.6 km away; #15: NA176 track 154.4 km away, TN426 track 15.7 km away; #19: EMODnet CDI hi_jun-ago_10_2009 (EDMO 590); #22: MGLN13MV track 12.0 km away. The remaining corridor sources are not traced.
- GEBCO's multibeam corridors are often narrow. For the PLAUSIBLE candidates the ≥ 1 km closure uses gravity-predicted or interpolated cells beside the corridor, so their full height is a model estimate, not a measurement.
- Base, ray and aspect metrics partly use gravity-predicted cells outside narrow corridors; `height_mb_only_m` (multibeam-only background) is reported alongside.
- The thresholds are judgement calls, not fitted values. Corridor-only candidates within 0.1 of the 0.75 core-TID threshold: #15 (0.690, WEAK), #25 (0.753, PLAUSIBLE); within 0.3 of the summit-SNR threshold 2.0: #22 (1.83), #23 (1.99), #24 (1.75), #25 (2.13).
- Literature: the search (below) cannot prove absence. National survey data were not checked for #17.
- Scope of "uncataloged": checked against Gevorgian et al. 2023, Kim & Wessel 2011, Yesson et al. 2011 (seamounts and knolls), Yesson et al. 2020, the GEBCO SCUFN gazetteer, and (south of 45°S only) the SCAR and New Zealand gazetteers. Not checked: ship-track seamount compilations (e.g. Hillier & Watts 2007), the Global Seafloor Geomorphic Features Map (Harris et al. 2014), regional censuses (e.g. Morato et al. 2008 for the Azores, the NIWA seamount database), and national naming bodies other than those above. #5 lies in the US Exclusive Economic Zone around American Samoa; US (ACUF) names and NOAA mapping holdings were not checked for it.
- Novelty class A means no catalog *point* (peak or knoll position) within 25 km. A Yesson et al. 2020 base polygon can reach closer: #11 lies 24.2 km from a Y20 base-polygon edge (outside it).

## Literature, gazetteer and cruise checks

- **Automated log.** `literature_search.py` ran 111 candidate-specific queries (cruise IDs at or near each summit, the three nearest SCUFN-named features within 500 km, and regional terms listed in `literature_review.csv`) against three engines; every request is logged in `literature_search_log.json`. Outcome by engine: crossref 111 OK / 0 failed; openalex 0 OK / 111 failed; semanticscholar 35 OK / 76 failed. Crossref's fuzzy matching returns mostly unrelated papers for such queries, so the log is an audit trail of what was searched, not evidence of absence.
- **Manual checks (the basis of the novelty call).** Gazetteers: GEBCO SCUFN for every candidate (catalog distances in the table); the SCAR Composite Gazetteer of Antarctica (40,571 records) and the New Zealand Gazetteer (54,796 records) cover only Antarctic and New Zealand waters, so they inform only the candidates south of 45°S (#2, #6, #10): 0 named places within 50 km (`gazetteer_v2.csv`). Cruise metadata (R2R, MGDS) for every swath at a summit; IBCSO v2 source IDs, EMODnet source references and R2R tracks (`provenance_v2.csv`); and targeted reading of the papers cited in `literature_review.csv` (one row per candidate; 13 of 25 rows cite a URL or DOI, the rest record a negative search). Every cited DOI (5) resolves through Crossref.

## Search funnel

- Channel 1 (Scripps 1′ `topo_27.1` topography, SRTM15+ V2.7 source-ID grid and `curv_34.1`): 80,299 raw peaks → 20,305 outside the five catalogs (20 km) → 7,406 morphology survivors → 629 stratified seeds evaluated at 15″ (0 failed) → 19 survivors.
- Channel 2 (GEBCO 2026 15″ along 2024–2026 GMRT swath tiles): 579 deep tiles (0 failed) → 5,727 raw peaks → 1,794 after an 18 km catalog pre-filter → 207 seeds evaluated (0 failed) → 6 survivors.
- Merged with 25 km de-duplication: 25 candidates.

## Limitations

Open items that the reviews identified and this release does not resolve:

- #2: the full text of Kipf et al. (2014), which describes the Marie Byrd Seamounts province whose south-western corner #2 lies in, was read at abstract level only. A description of #2 there cannot be ruled out.
- #9: we did not verify that Picard et al. (2018) map this edifice individually; the exclusion is the conservative call.
- National and cruise sources not read: the NIWA seamount database (#6), the MR12-05 cruise report (#10, JAMSTEC download failed), US ACUF names and NOAA holdings (#5, American Samoa EEZ), Japanese national data (#17). OpenAlex rejected all automated queries (HTTP 429); they were not retried.
- GMRT GridServer resamples on request, so independent fetches give GMRT closures and heights that differ by a few to a few tens of metres; no difference seen in review changed a tier or flag.
- The plausible candidates' heights rest partly on gravity-predicted or interpolated GEBCO cells; #11 and #22 are the weakest (see the secondary table).
- `closure_v2.py` refuses cutout windows that cross the antimeridian; none of these 25 does, but re-use elsewhere needs a fix.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python download_data.py            # topo_27.1, curv_34.1, SID_V2.7 grids (~1.4 GB) + catalogs and GMRT swath polygons (~0.24 GB)
python global_scan.py && python fast_gmrt_match.py && python verify_stratified.py
python scan_recent_multibeam.py && python verify_recent_mb.py
python audit_candidates.py && python closure_v2.py && python provenance_v2.py && python gazetteer_v2.py
python literature_search.py        # --resolve-only keeps the logged queries and only re-resolves cited DOIs
python classify_v2.py
python run_controls.py && python controls_v2.py
python make_figures_v2.py && python build_docs_v2.py
python verify_release.py           # re-fetches GEBCO/GMRT and recomputes; --offline uses caches
```

## Data

GEBCO Compilation Group (2026) GEBCO 2026 Grid, doi:10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa (via CEDA OPeNDAP); GEBCO 2022 and 2024 grids (CEDA); GMRT GridServer (`topo-mask`) and swath polygons; Scripps `topo_27.1` (1′ global topography), SRTM15+ V2.7 source-ID grid (`SID_V2.7`) and `curv_34.1` gravity gradient (topex.ucsd.edu); catalogs: Gevorgian et al. 2023 (doi:10.1029/2022EA002331; data doi:10.5281/zenodo.7718512), Kim & Wessel 2011 (doi:10.1111/j.1365-246X.2011.05076.x), Yesson et al. 2011 seamounts and knolls (doi:10.1016/j.dsr.2011.02.004; PANGAEA), Yesson et al. 2020 (doi:10.1594/PANGAEA.921688), IHO-IOC GEBCO Gazetteer (SCUFN). Provenance and gazetteer checks: IBCSO v2 source-ID grid and metadata (Dorschel et al. 2022, doi:10.1594/PANGAEA.937574), EMODnet Bathymetry source references (WFS), R2R cruise tracks and DOIs (rvdata.us), SCAR Composite Gazetteer of Antarctica (placenames.aq), New Zealand Gazetteer (LINZ).

## AI assistance

The pipeline, analysis and text were produced with AI coding assistants (Anthropic Claude and Google Gemini models) directed and reviewed by the author. The release was checked by an independent AI referee working only from this bundle and live public data.

## License and citation

Code and tables: MIT (`LICENSE`). Text and figures: CC-BY-4.0 (`LICENSE-docs`). How to cite: `CITATION.cff`. Repository: https://github.com/rpinho/antarctic-seamount-2026
