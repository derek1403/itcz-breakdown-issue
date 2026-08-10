"""BL 深度階梯 —— FCNv2 版（附錄 Fig. B15）。

與 run_bl_depth.py（Fig. B13 = Pangu 24h、Fig. B14 = Pangu 6h）**同一個方案**，
只換模式，所以三張圖可以直接對照：

    p_{n+1} = M(u0 + p_n) - M(u0) + f          （f 加在模式輸出上，非輸入）

實作上等同 Hakim & Masanam 的 make_steady：每步扣掉平均態的一步漂移。
已數值驗證 ref/ERA5_means 裡存的 mean_DJF_dt_24h 就是 Pangu 的 M(u0)-u0
（各變數 rms 差 ~1e-6），所以這裡對 FCNv2 直接用模式自己算一次 drift = M(u0)-u0，
與 B13/B14 是同一件事。

背景場：ic/u0_paperDJF_fcnv2.npz —— scripts/prep_paper_djf.py 由
data/ERA5_monthly_global/ERA5_monthly_climatology 建的 **00Z 1979-2019 DJF 平均**，
即 Hakim & Masanam 的 x-bar 定義；README §6 記錄它與論文官方 mean_DJF.h5 熱帶 RMSE < 1%。
（HM 官方的 mean_DJF.h5 只有 [z,q,t,u,v]+[msl,u10,v10,t2m]，餵不了 FCNv2 的 73 通道，
  所以必須走這個自建 IC。實測兩者 500hPa 高度場範圍 5030.4-5888.9 vs 5030.9-5888.4 m。）

水平加熱：與 B13/B14 逐字相同的 perturbations_ellipse(k=6, 0N, 120E, 10000km)。
垂直加熱：以「壓力」定義的箱型層（FCNv2 層序是 50->1000，與 Pangu 相反，
          所以一律用壓力值遮罩，不能用索引）。
每步增量：amp * step_hours/24（6h 算子拿 24h 的四分之一）。

輸出 output/bldepthfcnv2_<mode>_<amp>.h5：pz/vort850/tcwv、days、heating。

    PY=/home/pc/.conda/envs/pangu_env/bin/python
    $PY aux/investigation/paper_heating/run_bl_depth_fcnv2.py --days 12 --amps 0.5
"""
import argparse
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # -> itcz-breakdown-ai
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "aux/investigation/ref/DL-weather-dynamics"))

import panguweather_utils as pw                                    # noqa: E402
from itcz import config as cfgmod                                  # noqa: E402
from itcz.models.layout import G, State, get_layout                # noqa: E402
from itcz.models.operators import load_operator                    # noqa: E402
from itcz.plotting.tracker import relative_vorticity               # noqa: E402

KM = 1.0e3
# heated layer = 1000 hPa up to this top pressure (matches B13/B14 rungs).
# "SFC" (top=None) heats the 2-m temperature surface channel only.
TOPS = {"SFC": None, "BL1000": 1000, "BL925": 925, "BL850": 850,
        "BL700": 700, "BL500": 500, "EX": 50}

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--hours", type=int, default=6, help="FCNv2 is natively 6-hourly")
ap.add_argument("--days", type=float, default=12.0)
ap.add_argument("--amps", type=float, nargs="+", default=[0.5])
ap.add_argument("--depths", nargs="+", default=list(TOPS))
ap.add_argument("--background", default="paperDJF")
args = ap.parse_args()

STEP_HOURS = args.hours
NSTEPS = int(round(args.days * 24 / STEP_HOURS))
STEP_SCALE = STEP_HOURS / 24.0
OUT = os.path.join(ROOT, "aux/investigation/paper_heating/output")

cfg = cfgmod.load_config({"model": "fcnv2", "step_hours": STEP_HOURS,
                          "background": args.background})
lay = get_layout("fcnv2")
levels = np.asarray(lay.levels, dtype=float)          # 50 -> 1000 for FCNv2
p_pa = levels * 100.0
order = np.argsort(p_pa)

u0 = State.from_npz(cfgmod.ic_path(cfg, args.background, "fcnv2"), "fcnv2")
op = load_operator(cfg)

# one-off drift, exactly the quantity HM stores as mean_*_dt_<hours>h
print("computing drift = M(u0) - u0 ...", flush=True)
drift = op.step(u0) - u0

base = u0.arrays["state"]
k500 = lay.level_index(500)
base_z500 = base[lay.Z0 + k500].astype(np.float64) / G
base_u850, base_v850 = (a.astype(np.float64) for a in lay.get_uv(u0, 850))
base_vort850 = relative_vorticity(base_u850, base_v850)
base_tcwv = base[lay.TCWV].astype(np.float64)

lat = np.linspace(90.0, -90.0, 721)
lon = np.linspace(0.0, 360.0, 1440, endpoint=False)
shape2d = pw.perturbations_ellipse(lat, lon, 6, 0.0, 120.0, 10000.0 * KM)

print(f"model=fcnv2 {STEP_HOURS}h; background={args.background}; NSTEPS={NSTEPS} "
      f"({args.days:g} d); amps={args.amps}; depths={args.depths}; "
      f"shape max {shape2d.max():.3f}", flush=True)

for mode in args.depths:
    top = TOPS[mode]
    is_sfc = top is None
    vmask = (np.zeros_like(levels) if is_sfc
             else ((levels >= top) & (levels <= 1000)).astype(np.float32))   # by PRESSURE
    for amp in args.amps:
        outf = os.path.join(OUT, f"bldepthfcnv2_{mode}_{amp:g}.h5")
        if os.path.exists(outf):
            print(f"=== {mode} amp={amp} already done -> {outf}", flush=True)
            continue
        heat2d = (amp * STEP_SCALE * shape2d).astype(np.float32)
        heat3d = (vmask[:, None, None] * heat2d[None, :, :]).astype(np.float32)
        state = u0.copy()
        pz_d, vo_d, tw_d = [], [], []
        where = "2-m temperature (surface)" if is_sfc else f"levels {levels[vmask > 0].astype(int)} hPa"
        print(f"=== {mode} amp={amp} K/day = {amp * STEP_SCALE:g} K/step ({where}) ===", flush=True)
        for t in range(1, NSTEPS + 1):
            out = op.step(state)
            if is_sfc:
                out.arrays["state"][lay.T2M] += heat2d      # 2-m temperature channel
            else:
                lay.add_temperature(out, heat3d)            # f on the OUTPUT, as in B13/B14
            state = out - drift                   # make_steady
            s = state.arrays["state"]
            pz_d.append((s[lay.Z0 + k500].astype(np.float64) / G - base_z500).astype(np.float32))
            u850, v850 = (a.astype(np.float64) for a in lay.get_uv(state, 850))
            vo_d.append((relative_vorticity(u850, v850) - base_vort850).astype(np.float32))
            tw_d.append((s[lay.TCWV].astype(np.float64) - base_tcwv).astype(np.float32))
            print(f"  step {t}/{NSTEPS} (day {t * STEP_SCALE:g}) done", flush=True)
        with h5py.File(outf, "w") as h5f:
            h5f.create_dataset("pz", data=np.stack(pz_d))
            h5f.create_dataset("vort850", data=np.stack(vo_d))
            h5f.create_dataset("tcwv", data=np.stack(tw_d))
            h5f.create_dataset("days", data=np.arange(1, NSTEPS + 1) * STEP_SCALE)
            h5f.create_dataset("heating", data=heat2d)
            h5f.attrs["levels_hPa"] = levels[vmask > 0]
            h5f.attrs["surface_2t"] = is_sfc
            h5f.attrs["step_hours"] = STEP_HOURS
            h5f.attrs["amp_K_per_day"] = amp
            h5f.attrs["background"] = args.background
        print(f"  saved {outf}", flush=True)

print("ALL DONE")
