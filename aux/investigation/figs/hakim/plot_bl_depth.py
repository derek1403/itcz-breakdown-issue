"""Appendix Figs. B13-B15: boundary-layer DEPTH ladder for the EX/BL check.

Fig. B12 shows that external-mode heating (EX, 1000-50 hPa) and boundary-layer
heating (BL, 1000-700 hPa) give nearly identical 500-hPa height responses, as the
external-mode projection argument demands. These figures ask how far that holds:
the heated layer is thinned from the full column down to the 1000-hPa level alone,
on each of the three operators.

    --operator pangu24  Fig. B13   (24-h Pangu, 0.1 and 0.5 K/day)
    --operator pangu6   Fig. B14   (6-h Pangu,  0.5 K/day)
    --operator fcnv2    Fig. B15   (6-h FCNv2,  0.5 K/day)

Rows are the depth ladder, columns the amplitudes. Contour interval is 10 m
throughout, so all three -- and Fig. B12 -- are directly comparable. Only the
24-h ladder reuses the original EX/BL runs for its 1000-700 and 1000-50 rungs;
the other two ran all six depths themselves (those archives are 24-h Pangu).

Also able to write zeta'_850 and TCWV' versions from the same runs, which store
all three fields. They are supplementary: the paper cites only the 500z' panel,
because that is the field the projection argument is about.

Run:  PY=/home/pc/.conda/envs/pangu_env/bin/python
      $PY aux/investigation/figs/hakim/plot_bl_depth.py --operator pangu6
"""
import os
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import h5py
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))   # -> itcz-breakdown-ai
sys.path.insert(0, os.path.join(ROOT, "aux/investigation/ref/DL-weather-dynamics"))

import panguweather_utils as pw                                       # noqa: E402

NEW = os.path.join(ROOT, "aux/investigation/paper_heating/output")
OLD = os.path.join(ROOT, "aux/investigation/ref/DL-weather-dynamics/output")
MEANS = os.path.join(ROOT, "aux/investigation/ref/ERA5_means/")
OUTDIR = os.path.join(HERE, "exbl_depth_ladder")

DAY = 12                       # matches Fig. B12

# (row label, h5 path template) -- surface-sheet limit at the top, full column at the
# bottom. The 24-h ladder (Fig. B13) takes its 1000-700 and 1000-50 rungs from the
# original EX/BL runs; the 6-h ladder (Fig. B14) ran all six itself, since those two
# archives are 24-h and share nothing with it.
# The top rung heats the 2-m temperature surface channel only (thinner than any
# pressure layer); it lives in the NEW output dir for every operator.
LADDER_24H = [
    ("2 m\n(surface)",     os.path.join(NEW, "bldepth_SFC_{a:g}.h5")),
    ("1000 hPa",           os.path.join(NEW, "bldepth_BL1000_{a:g}.h5")),
    ("1000-925 hPa",       os.path.join(NEW, "bldepth_BL925_{a:g}.h5")),
    ("1000-850 hPa",       os.path.join(NEW, "bldepth_BL850_{a:g}.h5")),
    ("1000-700 hPa\n(BL)", os.path.join(OLD, "exbl_BL_{a:g}.h5")),
    ("1000-500 hPa",       os.path.join(NEW, "bldepth_BL500_{a:g}.h5")),
    ("1000-50 hPa\n(EX)",  os.path.join(OLD, "exbl_EX_{a:g}.h5")),
]
def _ladder(prefix):
    return [("2 m\n(surface)",     os.path.join(NEW, f"{prefix}_SFC_{{a:g}}.h5")),
            ("1000 hPa",           os.path.join(NEW, f"{prefix}_BL1000_{{a:g}}.h5")),
            ("1000-925 hPa",       os.path.join(NEW, f"{prefix}_BL925_{{a:g}}.h5")),
            ("1000-850 hPa",       os.path.join(NEW, f"{prefix}_BL850_{{a:g}}.h5")),
            ("1000-700 hPa\n(BL)", os.path.join(NEW, f"{prefix}_BL700_{{a:g}}.h5")),
            ("1000-500 hPa",       os.path.join(NEW, f"{prefix}_BL500_{{a:g}}.h5")),
            ("1000-50 hPa\n(EX)",  os.path.join(NEW, f"{prefix}_EX_{{a:g}}.h5"))]


LADDER_6H = _ladder("bldepth6h")        # Fig. B14, Pangu 6-h
LADDER_FCNV2 = _ladder("bldepthfcnv2")  # Fig. B15, FCNv2 6-h

# which ladder / how it is labelled, per --operator
OPERATORS = {
    "pangu24": (lambda: LADDER_24H, [0.1, 0.5], "Pangu, 24-h operator", ""),
    "pangu6":  (lambda: LADDER_6H,  [0.1, 0.5], "Pangu, 6-h operator", "_6h"),
    "fcnv2":   (lambda: LADDER_FCNV2, [0.1, 0.5], "FCNv2, 6-h operator", "_fcnv2"),
}

# field -> (h5 key, scale, contour interval, unit label for the title)
FIELDS = {
    "500z":  ("pz",      1.0,  10.0, "500-hPa geopotential height"),
    "vort":  ("vort850", 1e5,  1.0,  r"850-hPa relative vorticity ($10^{-5}$ s$^{-1}$)"),
    "tcwv":  ("tcwv",    1.0,  2.0,  r"column water vapour (kg m$^{-2}$)"),
}

os.makedirs(OUTDIR, exist_ok=True)
mean_pl, _, lat, lon = pw.fetch_mean_state(MEANS, zm=False)
base500 = mean_pl[0, 5] / 9.81
# North Pacific wave-train box: where the remote response of Figs. B12-B15 lives,
# and the box the amplitudes quoted in Appendix B.6 are measured over
NPAC = (((np.asarray(lat) >= 20) & (np.asarray(lat) <= 60))[:, None]
        & ((np.asarray(lon) >= 150) & (np.asarray(lon) <= 230))[None, :])
proj = ccrs.PlateCarree(central_longitude=180)


def load(path, key, day):
    """(field at nominal `day`, heating) or None when the key/run is unavailable.

    The step index is looked up in the run's own ``days`` array rather than assumed,
    so a 6-h run (4 saves per day) resolves the same nominal day as a 24-h one.
    """
    if not os.path.exists(path):
        return None
    with h5py.File(path, "r") as h5f:
        if key not in h5f:
            return None
        days = h5f["days"][:]
        i = int(np.argmin(np.abs(days - day)))
        if abs(days[i] - day) > 1e-6:
            return None                      # that day was never saved
        return h5f[key][i], h5f["heating"][:]


def ladder_figure(field, operator="pangu24", amps=None):
    key, scale, dc, unit = FIELDS[field]
    get_ladder, default_amps, opname, tag = OPERATORS[operator]
    ladder = get_ladder()
    AMPS = amps if amps is not None else default_amps
    # keep only rungs that carry this field: the older EX/BL archives store `pz`
    # alone, so the vort/tcwv ladders cover the four new depths only
    rows = [(lab, tmpl) for lab, tmpl in ladder
            if all(load(tmpl.format(a=a), key, DAY) is not None for a in AMPS)]
    if not rows:
        print(f"[skip] no {opname} run carries '{key}'")
        return
    fig, axes = plt.subplots(len(rows), len(AMPS),
                             figsize=(7.5 * len(AMPS), 3.5 * len(rows)),
                             subplot_kw={"projection": proj}, layout="constrained")
    # a single-amplitude ladder gives a 1-D axes array; force (nrow, ncol)
    axes = np.asarray(axes).reshape(len(rows), len(AMPS))
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.01, hspace=0.02)
    neg = list(np.arange(-6 * dc, -dc + 1e-6, dc))
    pos = list(np.arange(dc, 6 * dc + 1e-6, dc))
    drawn = 0
    for r, (label, tmpl) in enumerate(rows):
        for c, amp in enumerate(AMPS):
            ax = axes[r, c]
            got = load(tmpl.format(a=amp), key, DAY)
            if got is None:
                ax.set_axis_off()
                ax.text(0.5, 0.5, f"({os.path.basename(tmpl.format(a=amp))} missing)",
                        transform=ax.transAxes, ha="center", va="center", fontsize=12)
                continue
            data, heat = got
            data = np.asarray(data) * scale
            ax.contour(lon, lat, base500, levels=np.arange(4800, 6000, 60.), colors="0.6",
                       linewidths=0.5, transform=ccrs.PlateCarree())
            ax.contour(lon, lat, data, levels=neg, colors="b", linewidths=2,
                       transform=ccrs.PlateCarree())
            ax.contour(lon, lat, data, levels=pos, colors="r", linewidths=2,
                       transform=ccrs.PlateCarree())
            ax.contour(lon, lat, heat, levels=[0.5 * np.nanmax(heat)], colors="r",
                       linestyles="dashed", linewidths=3, transform=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, edgecolor="0.5", linewidth=0.4,
                           facecolor="0.92", zorder=-1)
            ax.coastlines(linewidth=0.4)
            ax.set_extent([40, 300, -55, 70], crs=ccrs.PlateCarree())
            drawn += 1
            # the response amplitude, so a panel whose field never reaches one
            # contour interval still reports how large it is (FCNv2 at 0.1 K/day)
            ax.text(0.995, 0.02, f"max = {np.abs(data[NPAC]).max():.0f}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=13,
                    fontweight="bold", zorder=10,
                    bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="0.6", alpha=0.85))
            if r == 0:
                ax.set_title(f"{amp} K/day", fontsize=22, fontweight="bold")
            if c == 0:
                ax.text(-0.035, 0.5, label, transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=16, fontweight="bold")
    fig.suptitle(f"Heated-layer depth ladder, {opname}: perturbation {unit} "
                 f"at nominal day {DAY}   (CI = {dc:g})", fontsize=20, fontweight="bold")
    out = os.path.join(OUTDIR, f"bldepth{tag}_{field}_day{DAY:02d}.png")
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}   ({drawn}/{len(rows) * len(AMPS)} panels drawn)")


if __name__ == "__main__":
    import argparse
    # Default to the 500z ladder alone -- that is Figs. B13/B14, and it is the field the
    # external-mode projection argument is about. The runs also store vort850/tcwv,
    # but rendering THOSE as contours is a poor choice: the paper draws vorticity as
    # filled shading everywhere (Figs. 3, D1, D5) precisely because a contoured
    # perturbation-vorticity field at CI = 1e-5 s^-1 is unreadable. Pass field names
    # explicitly if you want them, and switch to pcolormesh before using the result.
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--operator", default="pangu24", choices=list(OPERATORS),
                    help="pangu24 -> Fig. B13, pangu6 -> Fig. B14, fcnv2 -> Fig. B15")
    ap.add_argument("--amps", type=float, nargs="+", default=None)
    ap.add_argument("fields", nargs="*", default=None)
    a = ap.parse_args()
    for f in (a.fields or ["500z"]):
        ladder_figure(f, operator=a.operator, amps=a.amps)
    print("done")
