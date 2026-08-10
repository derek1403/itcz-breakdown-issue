"""Appendix Fig. A2 generator: Pangu integrated q vs FCNv2 native TCWV channel.

Replaces aux/verification/figures/04_tcwv_agreement.png, which was a 1 x 3 row
with three separate colorbars, non-bold text and no lat/lon axes. Same data path
as aux/verification/run_verification.py::check4_tcwv_agreement (the RAGASA IC,
the one state both models hold in their native layouts), so the RMSE quoted in
Appendix A and Section 2.2 is reproduced, not re-derived.

Layout requested for the paper:
  - ONE column, three rows (Pangu / FCNv2 / difference)
  - rows 1-2 share a single colorbar; row 3 carries its own
  - longitude labels only on the bottom row (shared); latitude labels on every row
  - bold text everywhere

Run with pangu_env python (paths anchored to repo root):
    /home/pc/.conda/envs/pangu_env/bin/python paper/pic/plot_figA2_tcwv.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import cartopy.crs as ccrs
import cartopy.mpl.ticker as cticker
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from itcz import config as cfgmod
from itcz.experiment.forcing import LAT, LON
from itcz.models.layout import State, get_layout

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figA2_tcwv_agreement.png")
EXTENT = [100, 300, -20, 40]          # same window as the verification figure
TCWV_LIM = (0, 70)                    # kg m^-2, shared by rows 1-2
DIFF_LIM = 5.0                        # kg m^-2, row 3

plt.rcParams.update({
    "font.size": 12,
    "font.weight": "bold",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

cfg = cfgmod.load_config()
pa = get_layout("pangu").tcwv(State.from_npz(cfgmod.ic_path(cfg, "ragasa", "pangu"), "pangu"))
fc = get_layout("fcnv2").tcwv(State.from_npz(cfgmod.ic_path(cfg, "ragasa", "fcnv2"), "fcnv2"))
diff = np.asarray(pa) - np.asarray(fc)
rmse = float(np.sqrt(np.mean(diff ** 2)))
bias = float(np.mean(diff))
print(f"RMSE={rmse:.3f} kg/m2  bias={bias:.3f} kg/m2")

PANELS = [
    (pa,   r"(a) Pangu:  $g^{-1}\!\int q\,dp$", "viridis", dict(vmin=TCWV_LIM[0], vmax=TCWV_LIM[1])),
    (fc,   r"(b) FCNv2:  native TCWV channel",  "viridis", dict(vmin=TCWV_LIM[0], vmax=TCWV_LIM[1])),
    (diff, r"(c) difference (Pangu $-$ FCNv2)", "RdBu_r",  dict(vmin=-DIFF_LIM, vmax=DIFF_LIM)),
]

fig = plt.figure(figsize=(9.2, 8.4))
axes, meshes = [], []
for k, (data, title, cmap, vlim) in enumerate(PANELS):
    ax = fig.add_subplot(3, 1, k + 1, projection=ccrs.PlateCarree(central_longitude=180))
    ax.coastlines(linewidth=0.5)
    ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
    ax.set_xticks(np.arange(EXTENT[0], EXTENT[1] + 1, 25), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(EXTENT[2], EXTENT[3] + 1, 20), crs=ccrs.PlateCarree())
    ax.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    if k == len(PANELS) - 1:                       # longitude labelled on the bottom row only
        ax.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    else:
        ax.set_xticklabels([])
    ax.gridlines(linewidth=0.3, linestyle=":", alpha=0.5)
    ax.set_title(title, fontweight="bold")
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")
    meshes.append(ax.pcolormesh(LON, LAT, data, cmap=cmap, shading="auto",
                                transform=ccrs.PlateCarree(), **vlim))
    axes.append(ax)

fig.subplots_adjust(left=0.09, right=0.86, top=0.895, bottom=0.06, hspace=0.24)


def _bar(mesh, y0, y1, label, **kw):
    """Thin vertical colorbar spanning [y0, y1] in figure coords, bold ticks."""
    cax = fig.add_axes([0.875, y0, 0.016, y1 - y0])
    cb = fig.colorbar(mesh, cax=cax, **kw)
    cb.set_label(label, fontweight="normal", fontsize=11)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    return cb


# one shared bar for rows 1-2, a separate one for row 3 (needs final bboxes)
fig.canvas.draw()
p0, p1, p2 = (ax.get_position() for ax in axes)
_bar(meshes[0], p1.y0, p0.y1, r"TCWV (kg m$^{-2}$)", extend="max")
_bar(meshes[2], p2.y0, p2.y1, r"$\Delta$TCWV (kg m$^{-2}$)", extend="both")

fig.suptitle(f"RAGASA initial condition:  RMSE = {rmse:.2f}   bias = {bias:.2f}"
             r"  kg m$^{-2}$", fontsize=14, fontweight="bold", y=0.975)
fig.savefig(OUT, dpi=150)
plt.close(fig)
print(f"[fig] {OUT}")
