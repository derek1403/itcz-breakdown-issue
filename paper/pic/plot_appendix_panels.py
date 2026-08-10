"""Appendix snapshot montages, paper-styled -- both fields for every run.

Reuses make_panels() from plot_fig3_panels.py so these inherit exactly the same
styling knobs (SIGMA_MULT, ELLIPSE_COLOR, DAYS, NCOL). Every vorticity montage in
the appendix now has its TCWV companion, so each run is rendered twice.

Filenames are content-based (background / operator), NOT figure numbers: the
appendix was renumbered once already and number-named files went stale.
Appendix B.3 and D map them as:

    panels_vort_djf24    Fig. B8     panels_tcwv_djf24    Fig. B9
    panels_vort_pangu6   Fig. D1     panels_tcwv_pangu6   Fig. D2
    panels_vort_fcnv6    Fig. D5     panels_tcwv_fcnv6    Fig. D6

The Gaussian 24-h headline run is Figs. D3/D4; it is not regenerated here
because it is already the main text's Fig. 3 (fig3_panels_vort.png) and
Fig. 4a (fig4a_panels_tcwv.png). Appendix B.1's envelope comparison comes
from plot_envelope_panels.py, not from here: `outputs/paperJAS/...` was
previously used as the "cosine-lobe" figure, but the `paper*` prefix denotes
a Hakim-Masanam-style BACKGROUND construction (cf. scripts/prep_paper_djf.py),
not an envelope -- that run is Gaussian, and it is no longer cited.

Run with pangu_env python (from anywhere):
    /home/pc/.conda/envs/pangu_env/bin/python paper/pic/plot_appendix_panels.py
"""
import os

from plot_fig3_panels import ROOT, make_panels

PIC = os.path.dirname(os.path.abspath(__file__))

# ellipse colour matches the main text: green on vorticity (Fig. 3), red on TCWV (Fig. 4a)
FIELD_COLOR = {"vort": "green", "tcwv": "red"}

RUNS = {
    "djf24":  "outputs/DJF/step1_pangu_DJF_Deep_2.5Kday",                 # DJF background
    "pangu6": "outputs/JAS/pangu6_Deep_2.5Kday_gauss/step1",              # 6-h Pangu operator
    "fcnv6":  "outputs/JAS/fcnv2_Deep_2.5Kday_gauss_sustained/step1",     # 6-h FCNv2 operator
}

for tag, run_rel in RUNS.items():
    run_dir = os.path.join(ROOT, run_rel)
    if not os.path.isdir(run_dir):
        print(f"[skip] {run_rel} missing")
        continue
    for field, color in FIELD_COLOR.items():
        out = os.path.join(PIC, f"panels_{field}_{tag}.png")
        make_panels(run_dir, out, field=field, ellipse_color=color)
