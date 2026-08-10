"""Appendix Fig. A1 generator: the four vertical heating profiles, paper-styled.

Replaces aux/verification/figures/03_vertical_profiles.png, which was a
verification artifact with plain fonts and only THREE curves — the `uniform`
profile was missing even though the caption, Section 3.3 and Appendix B.4 all
describe four. Profiles come straight from the production code
(src/itcz/experiment/forcing.py), so the figure cannot drift from what the runs
actually applied.

Styling matches plot_fig3_panels.py: bold + enlarged everywhere.

Run with pangu_env python (paths anchored to repo root):
    /home/pc/.conda/envs/pangu_env/bin/python paper/pic/plot_figA1_profiles.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from itcz.experiment.forcing import vertical_profile
from itcz.models.layout import get_layout

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figA1_vprofiles.png")

# order/colour follow the Section 3.3 table and Fig. B10 (B.4) so the reader can
# carry one colour key across the whole vertical-profile discussion
PROFILES = [("Deep", "C0"), ("Shallow", "C1"), ("uniform", "C2"), ("Stratiform", "C3")]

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

levels = np.asarray(get_layout("pangu").levels, dtype=float)   # 1000 ... 50 hPa

fig, ax = plt.subplots(figsize=(5.6, 6.4))
for name, color in PROFILES:
    ax.plot(vertical_profile(name, levels), levels, "-o", ms=4, lw=2.2,
            color=color, label=name)
ax.invert_yaxis()
ax.axvline(0.0, color="0.4", lw=1.0)
ax.set(xlabel="normalized heating $V(p)$", ylabel="pressure (hPa)",
       title="Vertical heating profiles")
ax.grid(alpha=0.3)
leg = ax.legend(fontsize=12, framealpha=0.9)
for txt in leg.get_texts():
    txt.set_fontweight("bold")
for lbl in ax.get_xticklabels() + ax.get_yticklabels():
    lbl.set_fontweight("bold")

fig.tight_layout()
fig.savefig(OUT, dpi=150)
plt.close(fig)
print(f"[fig] {OUT}")
