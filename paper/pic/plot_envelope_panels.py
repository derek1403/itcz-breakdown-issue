"""Appendix B.1 montages: the CONTROLLED horizontal-envelope comparison.

Renders Figs. B3-B6 from the two aiforum_repro runs, which differ from each
other in the horizontal envelope and in nothing else -- same JAS initial
condition (ERA5_means/mean_JAS.h5), same Deep vertical profile, same
2.5 K/day amplitude, same make_steady re-centering, same 16-day length:

    aiforum_JAS_gauss_Deep_amp2.5.h5   separable 2D Gaussian   (1_run_pangu_gauss.py)
    aiforum_JAS_Deep_amp2.5.h5         cos(8(phi-10)) x GC     (1_run_pangu.py)

NOTE (2026-07-23): Appendix B.1 previously showed
`outputs/paperJAS/step1_pangu_paperJAS_Deep_2.5Kday` as the "cosine-lobe"
figure. That run is a GAUSSIAN main-pipeline run on the Hakim-Masanam-style
JAS background -- the `paper*` prefix denotes a background construction
(cf. scripts/prep_paper_djf.py), not an envelope -- so it could not support an
envelope claim. The h5 pair above is the actual controlled comparison.

Styling follows plot_fig3_panels.py (bold, 2 x 3, one tall colorbar). These
runs store u850/v850/tcwv perturbations directly rather than model states, so
the montage is rendered here instead of through make_panels().

Run with pangu_env python (paths anchored to repo root):
    /home/pc/.conda/envs/pangu_env/bin/python paper/pic/plot_envelope_panels.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import cartopy.crs as ccrs
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from itcz.plotting.tracker import LAT, LON, _discrete, _make_ax, relative_vorticity

PIC = os.path.dirname(os.path.abspath(__file__))
H5DIR = os.path.join(ROOT, "aux/investigation/aiforum_repro/output")

DAYS = [1, 4, 6, 9, 12, 15]
NCOL = 3
EXTENT = [100, 290, 0, 45]          # matches plot.domain of the main pipeline
BAND = (0, 20, 120, 270)            # peak-tracking box, as in tracker

RUNS = {                            # tag -> (h5 stem, envelope name)
    "gauss": ("aiforum_JAS_gauss_Deep_amp2.5", "Gaussian envelope"),
    "cos":   ("aiforum_JAS_Deep_amp2.5",       "cosine-lobe envelope"),
}

plt.rcParams.update({
    "font.size": 12,
    "font.weight": "bold",
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

_MASK = (((LAT >= BAND[0]) & (LAT <= BAND[1]))[:, None]
         & ((LON >= BAND[2]) & (LON <= BAND[3]))[None, :])


def make_panels(stem, field, out, ellipse_color):
    with h5py.File(os.path.join(H5DIR, f"{stem}.h5"), "r") as h5f:
        days = h5f["days"][:]
        shape2d = h5f["shape2d"][:]
        data = ({d: relative_vorticity(h5f["u850"][i], h5f["v850"][i]) * 1e5
                 for i, d in enumerate(days) if d in DAYS} if field == "vort"
                else {d: h5f["tcwv"][i] for i, d in enumerate(days) if d in DAYS})

    if field == "vort":
        title_prefix, cbar_label = "850hPa vort anomaly", r"$\zeta'\times10^{5}$ (s$^{-1}$)"
        cmap, norm, levels = _discrete("seismic", 10.0, 1.0)
        ticks = levels[::2]
    else:
        title_prefix, cbar_label = "TCWV anomaly", r"TCWV (kg m$^{-2}$)"
        cmap, norm, levels = _discrete("BrBG", 40.0, 10.0)
        ticks = levels

    nrow = int(np.ceil(len(DAYS) / NCOL))
    fig = plt.figure(figsize=(6.2 * NCOL, 2.0 * nrow))
    axes, mesh = [], None
    for k, day in enumerate(DAYS):
        ax = _make_ax(fig, (nrow, NCOL, k + 1), EXTENT)
        axes.append(ax)
        ax.set_title(f"{title_prefix}  day {day}", fontsize=15, fontweight="bold")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight("bold")
        # heating footprint: half-peak contour of the run's OWN envelope, so the
        # same construction works for both the Gaussian and the cosine lobes
        ax.contour(LON, LAT, shape2d, levels=[0.5 * float(shape2d.max())],
                   colors=ellipse_color, linestyles="--", linewidths=1.3,
                   transform=ccrs.PlateCarree())
        if day not in data:
            ax.text(0.5, 0.5, f"(day {day} missing)", transform=ax.transAxes, ha="center")
            continue
        mesh = ax.pcolormesh(LON, LAT, data[day], cmap=cmap, norm=norm,
                             shading="auto", transform=ccrs.PlateCarree())
        if field == "vort":
            masked = np.where(_MASK, data[day], -np.inf)
            j, i = np.unravel_index(np.argmax(masked), masked.shape)
            ax.plot(LON[i], LAT[j], "kx", ms=7, mew=2, transform=ccrs.PlateCarree())

    fig.subplots_adjust(left=0.04, right=0.90, top=0.90, bottom=0.06, hspace=0.30, wspace=0.10)
    fig.canvas.draw()
    top, bot = axes[NCOL - 1].get_position(), axes[-1].get_position()
    cax = fig.add_axes([0.915, bot.y0, 0.008, top.y1 - bot.y0])
    cb = fig.colorbar(mesh, cax=cax, extend="both", ticks=ticks)
    cb.set_label(cbar_label, fontweight="normal", fontsize=11)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[fig] {out}")


def peaks(stem):
    """(peak zeta' x1e5, its day, peak TCWV', its day) inside the tracking band."""
    with h5py.File(os.path.join(H5DIR, f"{stem}.h5"), "r") as h5f:
        days = h5f["days"][:]
        vz = np.array([np.where(_MASK, relative_vorticity(h5f["u850"][i], h5f["v850"][i]),
                                -np.inf).max() for i in range(len(days))]) * 1e5
        tz = np.array([np.where(_MASK, h5f["tcwv"][i], -np.inf).max()
                       for i in range(len(days))])
    return vz.max(), days[vz.argmax()], tz.max(), days[tz.argmax()]


if __name__ == "__main__":
    for tag, (stem, name) in RUNS.items():
        for field, color in (("vort", "green"), ("tcwv", "red")):
            make_panels(stem, field, os.path.join(PIC, f"panels_{field}_env_{tag}.png"), color)
        v, vd, t, td = peaks(stem)
        print(f"  {name:22s} peak zeta'={v:5.1f} @d{vd}   peak TCWV'={t:5.1f} @d{td}")
