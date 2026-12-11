"""Release-v2 figures, all labels computed from catalog_v2.csv / controls tables.

fig1_catalog_v2.png  : global map coloured by release group + GMRT topo-mask hillshades of every
                       UNCATALOGED_ROBUST edifice + GEBCO 2022/2024/2026 profile for the RELOCATED knoll case.
fig2_controls_v2.png : (A) Stage-2 height recovery on Gevorgian benchmarks, (B) recall / pass rates with Wilson 95% CIs,
                       (C) summit gravity SNR vs closed-contour relief within 15 km (all GEBCO 2026 cells) for the 25 candidates.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LightSource

from analyzer import OceanDatasets, _bilinear_sample, wrap_lon_180
from audit_candidates import _fetch_hist_gebco

ROOT_DIR = Path(__file__).resolve().parent
GROUP_STYLE = {
    "UNCATALOGED_ROBUST": ("#e74c3c", "^", "Uncataloged, robust"),
    "UNCATALOGED_PLAUSIBLE": ("#f39c12", "o", "Uncataloged, plausible"),
    "UNCATALOGED_WEAK": ("#f7dc6f", "o", "Uncataloged, weak"),
    "PREVIOUSLY_MAPPED_REGIONAL_SURVEY": ("#af7ac5", "D", "Previously mapped (regional survey)"),
    "CATALOGED_KNOLL_REVISION": ("#5dade2", "s", "Cataloged Y11 knoll, revised"),
    "EXCLUDED_PUBLISHED_EDIFICE": ("#7f8c8d", "X", "Excluded: published"),
    "EXCLUDED_SATELLITE_OF_NAMED_SEAMOUNT": ("#bdc3c7", "X", "Excluded: satellite cone"),
}


def place_labels(ax, xs, ys, labels, fontsize=6.5, **kw):
    """Label points without overlap: try offsets (in points) around each marker, avoiding other labels and markers."""
    fig = ax.figure
    fig.canvas.draw()
    T = ax.transData
    pts = T.transform(np.column_stack([xs, ys]))
    scale = fig.dpi / 72.0
    offs = [(5, 4), (5, -11), (-5, 4), (-5, -11), (5, 14), (-5, 14), (5, -21), (-5, -21), (14, -4), (-14, -4),
            (5, 24), (-5, 24), (5, -31), (-5, -31)]
    boxes = []
    w_pt, h_pt = fontsize * 2.6, fontsize * 1.3
    for (px, py), lbl in sorted(zip(pts, labels), key=lambda t: -t[0][1]):
        best = None
        for dx, dy in offs:
            x0 = px + dx * scale - (w_pt * scale if dx < 0 else 0)
            y0 = py + dy * scale
            b = (x0, y0, x0 + w_pt * scale, y0 + h_pt * scale)
            hit = any(not (b[2] < c[0] or b[0] > c[2] or b[3] < c[1] or b[1] > c[3]) for c in boxes)
            hit |= any(b[0] - 4 * scale < qx < b[2] + 4 * scale and b[1] - 4 * scale < qy < b[3] + 4 * scale for qx, qy in pts)
            if not hit:
                best = (dx, dy, b)
                break
        if best is None:
            dx, dy = offs[0]
            x0 = px + dx * scale
            best = (dx, dy, (x0, py + dy * scale, x0 + w_pt * scale, py + (dy + h_pt) * scale))
        dx, dy, b = best
        boxes.append(b)
        far = abs(dy) > 12 or abs(dx) > 10
        ax.annotate(lbl, T.inverted().transform((px, py)), xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", va="bottom", fontsize=fontsize, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=kw.get("line", "0.4")) if far else None,
                    **{k: v for k, v in kw.items() if k != "line"})


def fmt_ll(lo, la):
    return f"{abs(la):.2f}{'N' if la >= 0 else 'S'} {abs(lo):.2f}{'E' if lo >= 0 else 'W'}"


def load_gmrt_mask(k, lo, la, half_km=14.0):
    # isotropic +-26 km GMRT topo-mask window fetched by closure_v2.py, so the +-14 km panel never runs past the window
    ds = xr.open_dataset(ROOT_DIR / f"data_cache/closure_v2/gmrt_iso26_{int(k):02d}.nc")
    nx, ny = int(ds["dimension"].values[0]), int(ds["dimension"].values[1])
    z = ds["z"].values.reshape((ny, nx))[::-1, :]
    glon = np.linspace(float(ds["x_range"].values[0]), float(ds["x_range"].values[1]), nx)
    glat = np.linspace(float(ds["y_range"].values[0]), float(ds["y_range"].values[1]), ny)
    cos_p = max(np.cos(np.radians(la)), 0.15)
    mx = np.abs(wrap_lon_180(glon - lo)) * 111.32 * cos_p <= half_km
    my = np.abs(glat - la) * 110.574 <= half_km
    return glon[mx], glat[my], z[np.ix_(my, mx)]


def fig1(cat):
    ds = OceanDatasets(use_opendap=True)
    robust = cat[cat.release_group == "UNCATALOGED_ROBUST"].sort_values("v1_rank")
    reloc = cat[cat.knoll_reloc_class == "RELOCATED_PRE_MB_KNOLL"]
    n_pan = len(robust) + (1 if len(reloc) else 0)
    ncol = 4
    nrow = int(np.ceil(n_pan / ncol))
    fig = plt.figure(figsize=(18, 6.2 + 4.3 * nrow), dpi=150)
    gs = gridspec.GridSpec(1 + nrow, ncol, height_ratios=[1.45] + [1.0] * nrow, hspace=0.62, wspace=0.30)
    ax = fig.add_subplot(gs[0, :])
    tb = ds.topo.values[::6, ::6]
    lo_b = ds.topo.coords["lon"].values[::6]
    la_b = ds.topo.coords["lat"].values[::6]
    ax.pcolormesh(lo_b, la_b, np.clip(tb, -7000, 0), cmap="Blues_r", shading="auto", vmin=-6500, vmax=200)
    ax.contourf(lo_b, la_b, tb, levels=[0, 9000], colors=["#2c2f33"])
    for g, (c, m, lbl) in GROUP_STYLE.items():
        sub = cat[cat.release_group == g]
        if len(sub) == 0:
            continue
        ax.scatter(sub.peak_lon, sub.peak_lat, s=70, c=c, marker=m, edgecolors="k", linewidths=0.7,
                   label=f"{lbl} (n={len(sub)})", zorder=5)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-78, 72)
    ax.set_title(f"{len(cat)} candidate edifices from the v1 search, re-classified in release v2 "
                 f"(labels = v1 rank)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8, framealpha=0.95, ncol=4)
    place_labels(ax, cat.peak_lon.values, cat.peak_lat.values, [f"#{int(k)}" for k in cat.v1_rank], color="white", line="white",
                 zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="black", ec="none", alpha=0.55))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    ls = LightSource(azdeg=315, altdeg=45)
    k = 0
    for _, r in robust.iterrows():
        a = fig.add_subplot(gs[1 + k // ncol, k % ncol])
        k += 1
        glon, glat, gz = load_gmrt_mask(r.v1_rank, r.peak_lon, r.peak_lat)
        cos_p = max(np.cos(np.radians(r.peak_lat)), 0.15)
        dx = wrap_lon_180(glon - r.peak_lon) * 111.32 * cos_p
        dy = (glat - r.peak_lat) * 110.574
        valid = np.isfinite(gz)
        zv = np.where(valid, gz, np.nanmin(gz))
        vmin, vmax = float(np.nanpercentile(gz, 2)), float(np.nanmax(gz))
        rgb = ls.shade(zv, cmap=plt.cm.viridis, vert_exag=2.0, blend_mode="soft", vmin=vmin, vmax=vmax)
        rgb[~valid, :3] = 0.82  # light grey = no GMRT multibeam data
        a.imshow(rgb, extent=[dx[0], dx[-1], dy[0], dy[-1]], origin="lower", aspect="equal")
        a.contour(dx, dy, gz, levels=np.linspace(vmin + 100, vmax - 50, 7), colors="white", linewidths=0.5)
        a.plot(0, 0, "o", ms=7, mfc="none", mec="white", mew=1.4)
        a.set_xlim(-14, 14)
        a.set_ylim(-14, 14)
        src = str(r.peak_gmrt_cruises).split("(")[0].strip() if r.summit_in_named_swath else "contributed grid"
        gap = f"{100 * (1 - r.gmrt_mask_cov_core):.0f}% of r<=5 km core unsounded" if r.gmrt_mask_cov_core < 0.999 else "r<=5 km core fully sounded"
        a.set_title(f"#{int(r.v1_rank)} {fmt_ll(r.peak_lon, r.peak_lat)} | {src}\n"
                    f"GMRT height {r.gmrt_pure_height_med_m:.0f} m; summit VGG {r.vgg_summit_E:.1f} E\n"
                    f"closed relief (r<=15 km) {r.closed_relief_all_m:.0f} m GEBCO; GMRT {r.closed_relief_gmrt_fill0_m:.0f}/{r.closed_relief_gmrt_fill025_m:.0f}/{r.closed_relief_gmrt_fill05_m:.0f} m (fill 0/0.25/0.5 km)\n"
                    f"{gap}; grey = no GMRT soundings", fontsize=7)
        a.set_xlabel("E-W (km)", fontsize=7.5)
        a.set_ylabel("N-S (km)", fontsize=7.5)
        a.tick_params(labelsize=7)
    if len(reloc):
        r = reloc.iloc[0]
        a = fig.add_subplot(gs[1 + k // ncol, k % ncol])
        cut = ds.fetch_cutout(r.peak_lon, r.peak_lat, half_km=65.0)
        hist = _fetch_hist_gebco(r.peak_lon, r.peak_lat)
        cos_p = max(np.cos(np.radians(r.peak_lat)), 0.15)
        s = np.linspace(-15, 15, 241)
        qlat = r.peak_lat + s / 110.574  # N-S profile through the 2026 summit

        def prof(z, lo, la):
            xr_ = wrap_lon_180(lo - r.peak_lon)
            o = np.argsort(xr_)
            zz = z[:, o]
            if la[1] < la[0]:
                la, zz = la[::-1], zz[::-1, :]
            return _bilinear_sample(zz.astype(float), xr_[o], la, np.zeros_like(s), qlat)
        for z, lo, la, st, lbl in ((hist["z22"], hist["lo22"], hist["la22"], "--", "GEBCO 2022"),
                                   (hist["z24"], hist["lo24"], hist["la24"], ":", "GEBCO 2024"),
                                   (cut["elev_hr"], cut["lon_hr"], cut["lat_hr"], "-", "GEBCO 2026")):
            a.plot(s, prof(z, lo, la), st, lw=1.8, label=lbl)
        a.set_title(f"#{int(r.v1_rank)} relocation test\nN-S GEBCO profile through the 2026 summit\n"
                    f"summit +{r.delta_2022_2026_m:.0f} m vs 2022; 2022 high {r.peak22_r15_offset_km:.1f} km away",
                    fontsize=7.4)
        a.set_xlabel("S-N offset (km)", fontsize=7.5)
        a.set_ylabel("Depth (m)", fontsize=7.5)
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
        a.tick_params(labelsize=7)
    fig.savefig(ROOT_DIR / "fig1_catalog_v2.png", bbox_inches="tight")
    plt.close(fig)


def fig2(cat):
    ctrl = pd.read_csv(ROOT_DIR / "controls_validation.csv")
    e2e = pd.read_csv(ROOT_DIR / "controls_e2e_recall.csv")
    summ = json.loads((ROOT_DIR / "controls_v2_summary.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.6), dpi=150)
    a = axs[0]
    gev = ctrl[ctrl.subtype == "gevorgian_abyssal_benchmark"]
    for grp, mk, col in (("orig13", "s", "#95a5a6"), ("rand20", "o", "#2980b9")):
        sub = gev[(gev.control_group == grp) & (gev.pass_all == True)]
        a.scatter(sub.ref_height_m, sub.height_m, marker=mk, c=col, edgecolors="k", label=f"{grp} Stage-2 pass (n={len(sub)})")
    h = e2e[(e2e.group == "new30") & (e2e.e2e_pass == True)]
    a.scatter(h.ref_height_m, h.s2_s1seed_height_m.astype(float), marker="^", c="#27ae60", edgecolors="k",
              label=f"new30 end-to-end pass (n={len(h)})")
    lim = [800, max(3500, float(np.nanmax(gev.height_m.fillna(0))) + 200)]
    a.plot(lim, lim, "k--", lw=1)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("Gevorgian et al. 2023 multibeam height (m)")
    a.set_ylabel("Pipeline height (m)")
    a.set_title("A. Height recovery on multibeam benchmarks", fontsize=10)
    a.legend(fontsize=7.5)
    a.grid(alpha=0.3)

    a = axs[1]
    e = summ["e2e"]["heldout50"]
    oos = pd.read_csv(ROOT_DIR / "controls_corridor_oos.csv")
    stc = pd.read_csv(ROOT_DIR / "controls_structural_heldout.csv")
    n_tall_oos = int((oos[oos.status == "EVALUATED"].height_m.astype(float) >= 1000).sum())
    n_tall_st = int((stc[stc.status == "EVALUATED"].height_m.astype(float) >= 1000).sum())
    rows = [
        ("Benchmarks\nStage-1\nseeded", e["s1_seeded"], e["n"]),
        ("Benchmarks\nend-to-end\nrecall", e["e2e_pass"], e["n"]),
        (f"Sanity check:\nTID=11 corridor\npoints passing\n({n_tall_oos} of {summ['corridor_oos']['n_evaluated']} ≥ 1 km tall)",
         summ["corridor_oos"]["n_pass_and_catalog_clear"], summ["corridor_oos"]["n_evaluated"]),
        (f"Sanity check:\nstructural lines\npassing\n({n_tall_st} of {summ['structural_heldout']['n_evaluated']} ≥ 1 km tall)",
         summ["structural_heldout"]["n_stage2_pass"], summ["structural_heldout"]["n_evaluated"]),
    ]
    from controls_v2 import wilson
    for i, (lbl, kk, nn) in enumerate(rows):
        p = kk / nn if nn else np.nan
        lo_, hi_ = wilson(kk, nn)
        a.bar(i, p, color=["#2980b9", "#27ae60", "#c0392b", "#8e44ad"][i])
        a.errorbar(i, p, yerr=[[p - lo_], [hi_ - p]], color="k", capsize=5)
        a.text(i, min(1.0, hi_) + 0.02, f"{kk}/{nn}", ha="center", fontsize=9)
    a.set_xticks(range(len(rows)))
    a.set_xticklabels([r[0] for r in rows], fontsize=7)
    a.set_ylim(0, 1.12)
    a.set_ylabel("Fraction (Wilson 95% CI)")
    a.set_title("B. Held-out recall; artefact sanity checks (not false-positive rates)", fontsize=10)
    a.grid(alpha=0.3, axis="y")

    a = axs[2]
    for g, (c, m, lbl) in GROUP_STYLE.items():
        sub = cat[cat.release_group == g]
        if len(sub):
            a.scatter(sub.vgg_summit_snr, sub.closed_relief_all_m, c=c, marker=m, s=60, edgecolors="k", label=lbl)
    a.axvline(2.0, color="k", ls=":", lw=1)
    a.set_xlabel("Summit VGG SNR (curv_34.1)")
    a.set_ylabel("Closed-contour relief within 15 km, GEBCO 2026 (m)")
    a.set_ylim(np.floor(cat.closed_relief_all_m.min() / 100) * 100 - 50, np.ceil(cat.closed_relief_all_m.max() / 100) * 100 + 80)
    a.axhline(1000, color="k", ls="--", lw=0.8)
    x_all = cat.vgg_summit_snr.values
    a.set_xlim(np.nanmin(x_all) - 0.35, np.nanmax(x_all) + 0.35)  # room for labels at the edges
    a.legend(fontsize=6.5, loc="upper left")
    place_labels(a, cat.vgg_summit_snr.values, cat.closed_relief_all_m.values, [f"#{int(k)}" for k in cat.v1_rank])
    a.set_title("C. Gravity support vs height, 25 candidates", fontsize=10)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT_DIR / "fig2_controls_v2.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cat = pd.read_csv(ROOT_DIR / "catalog_v2.csv")
    fig1(cat)
    fig2(cat)
    print("Saved fig1_catalog_v2.png, fig2_controls_v2.png")
