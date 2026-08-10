"""BL 深度階梯：把邊界層加熱的頂端從 1000 hPa 一路加厚，看 EX≈BL 等價性何時失效。

延伸 ref/DL-weather-dynamics/run_heating_exbl.py 的那組實驗（附錄 Fig. B12）。
除了加熱的垂直層與算子時間步之外，設定與該腳本逐字相同，這樣曲線才能放進同一張圖：
  DJF 平均態、赤道 120E 的 Gaspari-Cohn 橢圓、Pangu、make_steady 去漂移。

兩種算子（--hours）：
  24  -> Fig. B13。BL700 與 EX 兩層直接沿用既有的 exbl_{BL,EX}_<amp>.h5，
         所以只需補跑另外四個深度；輸出 bldepth_<mode>_<amp>.h5。
  6   -> Fig. B14。舊檔是 24h 的、完全不能沿用，六個深度全部自己跑；
         輸出 bldepth6h_<mode>_<amp>.h5。每步加熱量按 step_hours/24 縮放
         （與 §3.6 的「controlled counterpart」同一個約定），去漂移改用 6h tendency。

與原腳本的另一個差別：每步多存 850 hPa 渦度與 TCWV（原本只存 500z'），
這樣同一批 run 也能用論文的主要診斷量來讀。

輸出：pz/vort850/tcwv 各 (Nsteps,721,1440)、days（標稱天）、heating（每步增量）。
全核 CPU，實測約 1 分鐘/步。

    PY=/home/pc/.conda/envs/pangu_env/bin/python
    $PY aux/investigation/paper_heating/run_bl_depth.py                          # B13
    $PY aux/investigation/paper_heating/run_bl_depth.py --hours 6 --days 12       # B14
"""
import argparse
import os
import sys

import h5py
import numpy as np
import onnxruntime as ort
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # -> itcz-breakdown-ai
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "aux/investigation/ref/DL-weather-dynamics"))

import panguweather_utils as pw                                   # noqa: E402
from itcz.plotting.tracker import relative_vorticity              # noqa: E402

GRAV = 9.81
KM = 1.0e3

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--hours", type=int, default=24, choices=(6, 24),
                help="operator time step: 24 -> Fig. B13, 6 -> Fig. B14")
ap.add_argument("--days", type=float, default=20.0, help="integration length in days")
ap.add_argument("--amps", type=float, nargs="+", default=None,
                help="heating rates in K/day (default: 0.1 0.5 for 24 h, 0.5 for 6 h)")
ap.add_argument("--depths", nargs="+", default=None, help="subset of the depth ladder")
args = ap.parse_args()

STEP_HOURS = args.hours
NSTEPS = int(round(args.days * 24 / STEP_HOURS))
# K per STEP for a given K/day rate -- the "controlled counterpart" scaling of
# Section 3.6: a 6-h operator must receive a quarter of the 24-h increment.
STEP_SCALE = STEP_HOURS / 24.0
TAG = "" if STEP_HOURS == 24 else f"{STEP_HOURS}h"

# Pangu 層序 [1000,925,850,700,600,500,400,300,250,200,150,100,50] -> idx 0..12
# "SFC" is a special rung: heat the 2-m temperature surface channel only (the
# thinnest, most boundary-confined case), not any pressure level. It sits above
# 1000 hPa in the ladder.
ALL_LEV = {
    "SFC":    None,           # 2-m temperature only (surface channel idx 3)
    "BL1000": slice(0, 1),    # 1000
    "BL925":  slice(0, 2),    # 1000-925
    "BL850":  slice(0, 3),    # 1000-850
    "BL700":  slice(0, 4),    # 1000-700  (= BL of Fig. B12)
    "BL500":  slice(0, 6),    # 1000-500
    "EX":     slice(0, 13),   # 1000-50   (= EX of Fig. B12)
}
# The original 24-h ladder reused the existing exbl_{BL,EX} runs for those two
# rungs, so only the four inner depths were run new; SFC is new for all operators.
# A 6-h ladder shares nothing with the 24-h archives and runs every rung itself.
DEFAULT_DEPTHS = (["SFC", "BL1000", "BL925", "BL850", "BL500"] if STEP_HOURS == 24
                  else list(ALL_LEV))
LEV = {k: ALL_LEV[k] for k in (args.depths or DEFAULT_DEPTHS)}
AMPS = tuple(args.amps) if args.amps else ((0.1, 0.5) if STEP_HOURS == 24 else (0.5,))

with open(os.path.join(HERE, "config.yml")) as fh:
    config = yaml.safe_load(fh)
# 倉庫改組到 aux/ 之後，舊 config 的絕對路徑可能少一層（同 plot_exbl.py 的處理）
for k in ("path_mean", "path_output"):
    if not os.path.exists(config[k]):
        alt = config[k].replace("/itcz-breakdown-ai/", "/itcz-breakdown-ai/aux/")
        if os.path.exists(alt):
            config[k] = alt

mean_pl, mean_sfc, lat, lon = pw.fetch_mean_state(config["path_mean"], zm=False)
# the drift removal must use the tendency of the SAME lead as the operator
mean_pl_dt, mean_sfc_dt = pw.fetch_tendency(config["path_mean"], str(STEP_HOURS), zm=False)

levels = np.asarray(config["levels"], dtype=float)
p_pa = levels * 100.0
order = np.argsort(p_pa)                       # 由小到大壓力，給 trapz 用

# var 順序 [z,q,t,u,v]；level idx 2 = 850 hPa、5 = 500 hPa
base_z500 = mean_pl[0, 5].astype(np.float64)
base_u850 = mean_pl[3, 2].astype(np.float64)
base_v850 = mean_pl[4, 2].astype(np.float64)


def tcwv(qcol):
    """TCWV (kg/m^2) = (1/g)∫q dp，qcol shape (13,721,1440)。"""
    return np.trapezoid(qcol[order].astype(np.float64), x=p_pa[order], axis=0) / GRAV


base_tcwv = tcwv(mean_pl[1])
base_vort850 = relative_vorticity(base_u850, base_v850)

shape2d = pw.perturbations_ellipse(lat, lon, 6, 0.0, 120.0, 10000.0 * KM)   # 峰值 ~1

opts = ort.SessionOptions()
opts.intra_op_num_threads = os.cpu_count()
session = ort.InferenceSession(config["path_model"] + f"pangu_weather_{STEP_HOURS}.onnx",
                               sess_options=opts, providers=["CPUExecutionProvider"])

print(f"operator = pangu_weather_{STEP_HOURS}.onnx; NSTEPS = {NSTEPS} "
      f"({args.days:g} days); amps = {AMPS} K/day; depths = {list(LEV)}; "
      f"shape max {shape2d.max():.3f}", flush=True)

for mode, lslice in LEV.items():
    for amp in AMPS:
        outf = config["path_output"] + f"bldepth{TAG}_{mode}_{amp:g}.h5"
        if os.path.exists(outf):
            print(f"=== {mode} amp={amp} already done -> {outf}", flush=True)
            continue
        # per-STEP increment for a K/day rate (6-h operator gets a quarter of the 24-h one)
        heat2d = (amp * STEP_SCALE * shape2d).astype(np.float32)
        pl = np.copy(mean_pl)
        sfc = np.copy(mean_sfc)
        pz_days, vo_days, tw_days = [], [], []
        where = "2-m temperature (surface)" if lslice is None else \
            f"levels {levels[lslice].astype(int)} hPa"
        print(f"=== {mode} amp={amp} K/day = {amp * STEP_SCALE:g} K/step "
              f"({where}) ===", flush=True)
        for t in range(1, NSTEPS + 1):
            out_pl, out_sfc = session.run(None, {"input": pl, "input_surface": sfc})
            if lslice is None:
                out_sfc[3] = out_sfc[3] + heat2d                              # t2m (surface idx 3)
            else:
                out_pl[2, lslice] = out_pl[2, lslice] + heat2d[np.newaxis, :, :]   # var 2 = t
            out_pl = out_pl - mean_pl_dt
            out_sfc = out_sfc - mean_sfc_dt
            pl, sfc = out_pl, out_sfc
            pz_days.append(((pl[0, 5] - base_z500) / GRAV).astype(np.float32))   # 500z' (m)
            vo_days.append((relative_vorticity(pl[3, 2].astype(np.float64),
                                               pl[4, 2].astype(np.float64))
                            - base_vort850).astype(np.float32))                  # zeta'_850 (1/s)
            tw_days.append((tcwv(pl[1]) - base_tcwv).astype(np.float32))         # TCWV' (kg/m^2)
            print(f"  step {t}/{NSTEPS} (day {t * STEP_SCALE:g}) done", flush=True)
        with h5py.File(outf, "w") as h5f:
            h5f.create_dataset("pz", data=np.stack(pz_days))
            h5f.create_dataset("vort850", data=np.stack(vo_days))
            h5f.create_dataset("tcwv", data=np.stack(tw_days))
            # nominal day of each saved step (integers for 24 h, quarters for 6 h)
            h5f.create_dataset("days", data=np.arange(1, NSTEPS + 1) * STEP_SCALE)
            h5f.create_dataset("heating", data=heat2d)
            h5f.attrs["levels_hPa"] = np.array([]) if lslice is None else levels[lslice]
            h5f.attrs["surface_2t"] = lslice is None
            h5f.attrs["step_hours"] = STEP_HOURS
            h5f.attrs["amp_K_per_day"] = amp
        print(f"  saved {outf}", flush=True)

print("ALL DONE")
