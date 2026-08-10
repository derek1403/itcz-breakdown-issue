# FIGURES_TODO — 執行狀態（2026-07-23 更新）

```說明
執行紀錄 + 排程。outputs/ 是「一個實驗一個資料夾、步驟為子資料夾」的結構
（pangu24_Deep_2.5Kday_gauss/step{1..4}），每個資料夾都有 heating_dist_check.png
與 config.yaml。

2026-07-23 附錄改版（見本檔末「2026-07-23」段）：附錄圖已全部重新連號，
且圖檔名一律改成內容命名、不再把圖號寫進檔名 —— 之前 figB1d_*/figB2_* 這種
命名在改版後全部對不上，是這次踩到的坑。
```

## 圖 ↔ run 對應

正文（編號未動）：

| 圖 | 來源 |
|---|---|
| Fig 2（四合一強迫圖） | `../outputs/JAS/pangu24_Deep_2.5Kday_gauss/heating_dist_check.png`（`plot_heating_fig1.py`） |
| Fig 3 / 4a | `pic/fig3_panels_vort.png`、`pic/fig4a_panels_tcwv.png`（源 `pangu24_Deep_2.5Kday_gauss/step1`） |
| Fig 4b | `plot_fig4b_timeseries.py` |
| Fig 5 / 6 / 7 / 8 / 9 | `make_figs.py fig5 / fig7 / fig8 / fig9`；Fig 6 = `figs/hakim/.../profiles4_vort850_day12.png` |

附錄（2026-07-23 全部重新連號）：

| 圖 | 檔案 | 來源 run |
|---|---|---|
| A1 | `pic/figA1_vprofiles.png` | `plot_figA1_profiles.py`（四條剖面，直接呼叫 forcing.vertical_profile） |
| A2 | `pic/figA2_tcwv_agreement.png` | `plot_figA2_tcwv.py`（RAGASA IC，pangu vs fcnv2） |
| A3 | `../outputs/JAS/ic_JAS_check.png` | `plot_heating_fig1.py` 第二張 |
| B1 / B2 | `aiforum_repro/figs/heating_dist_gauss.png`、`heating_dist.png` | 兩種水平包絡的足跡 |
| B3–B6 | `pic/panels_{vort,tcwv}_env_{gauss,cos}.png` | `plot_envelope_panels.py`，源 `aiforum_repro/output/aiforum_JAS_{gauss_,}Deep_amp2.5.h5` |
| B7 | `pic/overlay_amp_sweep.png` | `make_figs.py figamps` |
| B8 / B9 | `pic/panels_{vort,tcwv}_djf24.png` | `plot_appendix_panels.py`，源 `outputs/DJF/step1_pangu_DJF_Deep_2.5Kday` |
| B10 | `pic/overlay_profiles.png` | `make_figs.py figprofiles` |
| B11 | `figs/hakim/exbl_evolution_Deep_Sha_Uni_Str/profiles4_500z_day20.png` | `plot_profiles4_500z.py` |
| B12 | `figs/hakim/exbl_evolution_EX_BL/day12.png` | `DL-weather-dynamics/plot_exbl.py` |
| B13 | `figs/hakim/exbl_depth_ladder/bldepth_500z_day12.png` | `plot_bl_depth.py`，源 `paper_heating/output/bldepth_*.h5` |
| C1 | `../obs/2023-09_WPac_triple-plus/rollup_IR_Aug30-Sep06.jpg` | 觀測 |
| D1 / D2 | `pic/panels_{vort,tcwv}_pangu6.png` | `pangu6_Deep_2.5Kday_gauss/step1` |
| D3 / D4 | `pic/fig3_panels_vort.png`、`pic/fig4a_panels_tcwv.png` | = Fig 3 / 4a |
| D5 / D6 | `pic/panels_{vort,tcwv}_fcnv6.png` | `fcnv2_Deep_2.5Kday_gauss_sustained/step1` |
| D7 | `pic/overlay_6h_models.png` | `make_figs.py fig6h_models` |

⚠ **`outputs/paperJAS/` 不是餘弦包絡的 run**。`paper*` 前綴指的是
Hakim & Masanam 式的「背景場建法」（見 `scripts/prep_paper_djf.py`），不是加熱包絡；
該 run 用的是高斯加熱。舊 Fig. B1d 誤把它當成餘弦包絡圖，已於 2026-07-23 撤換
（詳見本檔末）。餘弦 vs 高斯的受控比較只有 `aiforum_repro` 那組。

## 排隊中（CPU 空了再跑）

### Q2. Day-1 manifold-shock 判別實驗（logic/discussion4.3.md §6；都很便宜）

config 級細節（pangu 一律 `device: cpu` 全核，見 Q5 教訓）：

1. **圓形斑強迫**：spec `outputs/JAS/pangu24_Deep_2.5Kday_gauss_circle/`，
   config = 主線複製 + `device: cpu`、`driver: {n_days: 3, forcing_days: 3}`、
   `forcing: {lat_halfwidth: 12.8, lon_halfwidth: 12.8}`（σφ=σλ≈6.4°，中心不動）。
   只跑 step1。判讀：day-1 條紋方向/全域性是否與橢圓版相同。
2. **搬到 10°S**：spec `outputs/JAS/pangu24_Deep_2.5Kday_gauss_10S/`，
   config = 主線複製 + `device: cpu`、`driver: {n_days: 3, forcing_days: 3}`、
   `forcing: {center_lat: -10.0}`。只跑 step1。
3. **day-1 振幅標度**：✅ 不用新 run 了 —— Q5 的 0.5/1/5/10 掃描每個 run 的
   pert_001 就是資料，加上主線 2.5，共五點；算條紋帶（例如 40–60°N 或熱帶外）
   RMS 對 amp 作圖，看線性/飽和。
4. **白噪聲探針**（腳本不是 config）：u0 + N(0, ~0.05 K) 微擾（只加 T 通道即可），
   re-center 1–2 步、f=0，看 u' 的偏好模態（預期緯向條紋自浮現 = J 的結構）。
   可仿 scripts/run_step1.py 寫 20 行小腳本；pangu24、device: cpu。

### Q4.（可選，§3.4 防身）β 與上界 p* 敏感度 + Deep/Shallow 小 ensemble
- β ∈ [0.4, 0.8]、p* ∈ [800, 700] 掃過確認四組排序不變（純計算）。
  注意：Deep/Shallow 的 S 比值與 β 無關（兩者 Q_B=0，比值=1.15/0.92 釘死），
  所以 β 敏感度只需要看正弦組 vs uniform 的分離。β 已定案 0.55（單一校準條件、
  正文 Deep 列標 "(calibration)"）。
- Deep/Shallow 各 3–5 member IC 微擾 ensemble，確認兩者峰值順序確實不可分辨
  （reviewer 若追問 1.66 vs 1.41 才需要）。

### Q5. 振幅掃描重跑（進行中，2026-07-05；CPU 全核）
舊 B.2 圖（`aux/investigation/figs/sweep/pangu/timeseries_amps.png`）不能用：
sweep_fcnv2_fast.py 產出，資料夾名取自 --model（=pangu）但**圖題是寫死的
"fcnv2 paperDJF"**（腳本 119 行），且設定為 paperDJF 冬季背景 + 舊 cos 加熱 +
7 天脈衝 + 振幅 3/5/7 —— 與主線全不匹配。已補跑正確設定：

- spec（已建、已開跑）：`outputs/JAS/pangu24_Deep_{0.5,1,5,10}Kday_gauss`，
  config.yaml = 主線 pangu24_Deep_2.5Kday_gauss 逐字複製，只改兩處：
  `forcing.amp_K_per_day: <0.5|1|5|10>` 與新增頂層 `device: cpu`
  （**你提醒的教訓已吃進去：pangu 在本機 GPU 會退回單核 CPU（~2 min/步），
  必須 device: cpu 走 root config 的 cpu_num: -1 全核；fcnv2 才用 GPU**）。
  其餘同主線：JAS、gauss、Deep、n_days 20、forcing_days 20（持續）。
- 只跑 step1：`$PY scripts/run_step1.py --exp outputs/JAS/pangu24_Deep_<A>Kday_gauss --no_plot`
  （log: `outputs/JAS/logs/amp_sweep_20260705.log`；2.5 K/day 重用主線 run）。
- 圖：`$PY paper/pic/make_figs.py figamps` → `pic/overlay_amp_sweep.png`
  （2026-07-23 前叫 `figB2_amp_sweep.png`；附錄 B.2 現為 Fig. B7）。
- ✅ 已跑完（你完成）、圖已入 B.2；2026-07-05 最終檢查時我用 tracker 重算四個
  新 run 全部命中你寫的數字（64.0@d19 / 63.3@d15 / 68.1@d12 / 42.3@d9；TCWV
  34.6→61.2 單調）。§3.3 已由你改寫成「水氣單調、渦度非單調、2.5 近最優」——
  與數據一致；methodology §2.4/§2.5 的舊敘述（1.5–3 bracket、0.1–20 範圍）已同步修正。

## 已完成（歷史紀錄）

- fig9 model-vs-obs、方法示意圖（現 Fig. 1）、fig5、fig7、fig8：均已產出並嵌入；
  你之後重繪了幾乎所有圖（fig3/fig4a/fig4b/B1d/B3/D1 等改由 pic/ 下你的腳本產生）。
- DJF 高斯對照（ζ' 14.1 @d9 / TCWV 45.8）；Step3/4 24h 重跑（79.0 @d9；ζ≡0/52.6）；
  6h 持續加熱（leibniz，ζ' 101.4 @d12 / TCWV 77.3）。
- Appendix 原 Fig. A1（aux forcing ellipse）已移除：該水平加熱只用於 aux 驗證、
  從未用於 output run（且疑長不出渦旋，待確認）；A 編號順移（A1=垂直剖面、A2=TCWV 一致性、A3=背景）。
- **Q1（垂直分布）已由你跑完**（pangu24_{Stratiform,Shallow,uniform}_2.5Kday_gauss）；
  §3.3 新表定稿、§3.4 依 FTR/Q3 筆記全面改寫成「低層 PV 源」理論
  （S = 內部梯度 + β·邊界 sheet 對 ζ'；⟨Q⟩_BL 對 TCWV'；見 logic/results3.4.md）；
  Appendix B.4 疊圖 = `make_figs.py figprofiles` → `pic/overlay_profiles.png`
  （2026-07-23 前叫 `figB4_profiles_overlay.png`；現為 Fig. B10）。
- **Q3（F₀ 表）已結案**：三種 F₀ 定義都 fit 不了資料（你的 FTR 筆記），由上述雙泛函理論取代。

## 定稿數字（24h 高斯套組）

| Run | peak ζ' (10⁻⁵ s⁻¹) | peak TCWV' (mm) |
|---|---|---|
| Step 1 standard | 89.4 @ d12 | 48.4 @ d14 |
| Step 2 moisture-locked | 5.5（抑制 ~94%） | ≡ 0 |
| Step 3 moisture-only init | 79.0 @ d9 | 42.3 @ d11 |
| Step 4 wind-locked | ≡ 0 | 52.6 @ d16 |
| DJF control | 14.1 @ d9（~6× 弱） | 45.8 @ d15（與 JAS 幾乎同） |
| 6h sustained | 101.4 @ d12 | 77.3 @ d16 |
| amp 0.5 | 64.0 @ d19 | 34.6 @ d20 |
| amp 1 | 63.3 @ d15 | 39.2 @ d18 |
| amp 5 | 68.1 @ d12 | 50.7 @ d18 |
| amp 10 | 42.3 @ d9 | 61.2 @ d20 |
| profiles（2.5）| Shallow 76.1 / uniform 54.0 / Strat 8.3 | Shallow 51.7 / uniform 69.2 / Strat 16.3 |

## 2026-07-23 附錄改版（本次）

使用者要求六件事，全部落在附錄：

1. **Fig. A1 重繪** —— 改粗體，並補上第四條 `uniform` 剖面（舊圖只有三條，
   caption 卻寫四條）。新腳本 `pic/plot_figA1_profiles.py`。
2. **Fig. A2 重繪** —— 單欄三列、row1+row2 共用 colorbar、row3 自己一個、
   標經緯度（經度只標最下面一列、緯度每列都標）、全粗體。
   新腳本 `pic/plot_figA2_tcwv.py`；RMSE 重算 = 3.56 kg/m²（與正文 3.6 一致）。
3. **Fig. A3** —— colorbar ticks 改粗體；風標從 (0.9, 1.03) 移到圖下方
   （原本壓住標題右端）。改 `pic/plot_heating_fig1.py` 第二張；Fig 2 逐 pixel 不變。
4. **每張渦度演變圖補水氣圖** —— B.1 的 B5/B6、B.3 的 B9、D 的 D2/D4。
5. **Fig. B12 標出加熱層** —— row label 改成 `EX (1000–50 hPa)` / `BL (1000–700 hPa)`；
   新增 §B.6 邊界層厚度階梯 = Fig. B13（見下）。
6. **FCNv2 6h 對照** —— 新 run + D5/D6/D7。

### 新跑的 run

- `outputs/JAS/fcnv2_Deep_2.5Kday_gauss_sustained/`（GPU）：與
  `pangu6_Deep_2.5Kday_gauss` 除了 `model` 之外逐欄相同（6h、JAS、Deep、2.5 K/day、
  forcing_days 20），所以 D1/D2 vs D5/D6 是純模式對比。
  ⚠ 舊的 `fcnv2_Deep_2.5Kday_gauss` 是 **7 天脈衝**（forcing_days: 7），
  配對的是 `pangu6_Deep_2.5Kday_gauss_pulse7d`，不是 D1。
- `aux/investigation/paper_heating/output/bldepth_{BL1000,BL925,BL850,BL500}_{0.1,0.5}.h5`
  （CPU 全核，8 組，各 20 天）：`run_bl_depth.py`，設定與 EX/BL 那組逐字相同
  （DJF 平均態、0°N/120°E GC 橢圓、Pangu 24h、make_steady），只改加熱層。
  比原腳本多存 `vort850`、`tcwv`（原本只有 `pz`）。

### ⚠ 改版中發現並修正的錯誤：舊 Fig. B1d 用錯 run

舊 B.1 用 `outputs/paperJAS/step1_pangu_paperJAS_Deep_2.5Kday` 當「餘弦包絡」圖。
但 `paper*` 前綴指的是 **背景場建法**（Hakim & Masanam 式 00Z 時間平均，
見 `scripts/prep_paper_djf.py`），不是加熱包絡 —— 而且主 pipeline 的 forcing.py
根本沒有 cos 選項（root config.yaml 註解就寫著 "cos not yet ported"）。
那個 run 其實是**高斯**加熱、只是換了背景場。

連帶地，舊文「峰值渦度大約差兩倍」是拿 aiforum 的 cos run（39.8）去比主線高斯
headline run（89.4）—— 兩者背景場與 pipeline 都不同，不是包絡效應。

**已改為真正受控的比較**：`aiforum_repro` 的兩個 run 只差水平包絡
（`1_run_pangu_gauss.py` vs `1_run_pangu.py`，同 IC / 同 Deep 剖面 / 同 2.5 K/day /
同 make_steady / 同 16 天），實測：

| 包絡 | peak ζ′ (10⁻⁵ s⁻¹) | peak TCWV′ (mm) | 面積加權足跡 |
|---|---|---|---|
| 高斯 | 47.3 @ d14 | 44.5 @ d15 | 4.07e4 |
| 餘弦波瓣 | 39.8 @ d13 | 45.3 @ d15 | 3.55e4 |

→ 渦度差 19%（與足跡差 15% 同量級）、水氣幾乎相同。結論方向不變（包絡不控制
現象的性質），但數字與理由都要改。另外舊文說餘弦是「正負交替」也不對：
`perturbations_ellipse` 在第一個零交叉處截斷，實際 min = 0，是單一正瓣。

`outputs/paperJAS/` 因此不再被論文引用（run 本身留著，它是背景場敏感度測試）。

### B.6 結果（Fig. B13，2026-07-23）

day 12、北太平洋波列框（20–60°N, 150–230°E）的 max|z′₅₀₀|，以及與 EX 全柱反應
在圖面範圍上的面積加權空間相關：

| 加熱層 | 柱加熱佔比 | max\|z′₅₀₀\| (m) 0.1 / 0.5 K/day | corr with EX |
|---|---|---|---|
| 1000 | 7% | 11.5 / 95.5 | 0.90 / 0.93 |
| 1000–925 | 15% | 23.2 / 118.6 | 0.99 / 0.99 |
| 1000–850 | 26% | 24.7 / 120.2 | 0.99 / 0.99 |
| 1000–700 (BL) | 38% | 26.3 / 125.1 | 0.99 / 0.97 |
| 1000–500 | 58% | 23.5 / 122.9 | 1.00 / 1.00 |
| 1000–50 (EX) | 100% | 23.7 / 122.7 | 1.00 / 1.00 |

→ **只加熱最低兩層（1000–925，柱加熱 15%）就能複製全柱反應的 97–98%**，
投影論證成立且比預期更穩固；唯一失效的是只加熱 1000 hPa 單層
（振幅掉到一半 / 78%、相關 0.90 / 0.93）—— 這是離散化下限（單層沒有可解析的
垂直厚度、上方緊鄰的補償梯度把源部分抵消），不是論證失敗。

統計腳本（一次性）：scratchpad `bl_ladder_stats.py`；圖：`plot_bl_depth.py`。
⚠ 同一批 run 也存了 vort850/tcwv，但**不要用等值線畫**：擾動渦度場用 CI=1e-5
畫出來是一團亂（論文各處畫渦度一律用填色）。`plot_bl_depth.py` 預設只出 500z，
要別的欄位得在命令列明指，並先改成 pcolormesh。

### Fig. D7 數字（6h，Pangu vs FCNv2）

| 設定 | Pangu ζ′ / TCWV′ | FCNv2 ζ′ / TCWV′ |
|---|---|---|
| 2.5 K/day 持續 | 101.4 @d12 / 77.3 @d16 | 38.9 @d8.75 / 39.2 @d15 |
| 2.5 K/day 7天脈衝 | 79.8 @d11.5 / 70.0 @d15.5 | 39.2 @d8.75 / 37.9 @d15 |
| 5 K/day 持續 | 39.5 @d6.75 / 93.3 @d16 | 38.4 @d11.75 / 39.2 @d16 |
| 10 K/day 持續（僅 fcnv2） | — | 70.1 @d8.75 / 44.1 @d13 |

FCNv2 三組幾乎重疊（振幅差兩倍、脈衝 vs 持續都不動），但 10 K/day 會動 →
**門檻式而非飽和**，與 §3.5「FCNv2 需要大得多的振幅」一致。已確認加熱有正確施加：
第一步 850hPa T′ 峰值 FCNv2 0.240 / 0.487 K（2.5 / 5），Pangu 0.395 / 0.798 K，
嚴格 2 倍標度。

### ⚠ 待你決定：§3.6 的「ζ′ ≈ 101 vs 89」

追 D7 數字時發現：peak 追蹤框是 0–20°N, 120–270°E，**6h run（兩個模式都是）的
band 最大值常落在框最東端的中美洲外海，不在被加熱的帶子上**。
day 12：pangu6 band max 101.4 在 (19°N, 252°E)，但 140–220°E 帶內只有 12.4；
24h 主線 run 沒這問題（day12 的 89.4 就在帶上，18°N, 173°E）。

也就是說 §3.6 現在寫的「peak amplitudes are also inflated（ζ′ ≈ 101 vs 89）」
其實是拿「中美洲外海的高頻擾動」比「帶子上的渦旋」。§3.6 本來就把 6h 的差異
歸因於 land-anchored clutter，方向沒錯，但這句話的比較基礎要改。
附錄 D 已加上這個 caveat（連同 day-12 的實測位置），正文 §3.6 尚未動 —— 等你指示。

## 2026-07-24 追加：B14/B15 —— BL 深度階梯的算子/模式對照

使用者要求把 Fig. B13 的深度階梯實驗也用 pangu06 與 fcnv2 各做一張，編為 B14、B15。
（B14/B15 接在 B13 之後，附錄 B 變成 B1–B15；C1 與 D1–D7 不動、正文引用 B11/B12 不動，
  所以沒有連號連鎖。）

### ⚠ 更正我先前的誤判：FCNv2 其實可以跑 HM 設定

先前我說「FCNv2 不能用 B13 的 HM 設定（缺 100m 風、地面氣壓等通道）」——這句只對了一半。
HM 官方的 `mean_DJF.h5` 確實餵不了 FCNv2（只有 [z,q,t,u,v]+4 個地面場），但**本倉庫早就自建了
FCNv2 版的 HM 背景**：`ic/u0_paperDJF_fcnv2.npz`，由 `scripts/prep_paper_djf.py` 從
`data/ERA5_monthly_global/ERA5_monthly_climatology` 取 **00Z 1979-2019 DJF 平均**（正是 HM 的 x-bar
定義）建成，73 通道齊全。README §6 記錄它與 HM 官方 mean_DJF.h5 熱帶 RMSE < 1%；我另外驗證兩者
500hPa 高度場範圍 5030.4-5888.9 vs 5030.9-5888.4 m。所以 B15 不用重新平均。

### 三張圖同一個方案（可直接對照）

已數值驗證 HM 存的 `mean_DJF_dt_24h` 就是 Pangu 的模式漂移 M(u0)-u0（各變數 rms 差 ~1e-6），
所以 B13/B14/B15 都是同一個遞迴 `p_{n+1} = M(u0+p_n) - M(u0) + f`（make_steady）：
- **B13** = Pangu 24h（既有，0.1 與 0.5 K/day）
- **B14** = Pangu 6h（`run_bl_depth.py --hours 6 --days 12 --amps 0.5`，6h tendency、每步 0.125 K）
- **B15** = FCNv2 6h（`run_bl_depth_fcnv2.py --days 12 --amps 0.5`，背景 paperDJF、GPU）

新腳本 `run_bl_depth_fcnv2.py`；`run_bl_depth.py` 與 `plot_bl_depth.py`、stats 都改成
`--hours/--operator` 可選 pangu24/pangu6/fcnv2。B13 已回歸驗證數字與圖都不變（圖只多了標題標算子）。
⚠ FCNv2 層序是 50→1000（與 Pangu 相反），加熱層一律用**壓力值**遮罩，不能用索引。

### B15（FCNv2）結果：外部模態投影等價性「破功」——真結果，不是雜訊

day 12、0.5 K/day，corr 對「全柱 EX」與對「1000-700 BL」兩個基準：

| 加熱層 | max\|z500\| (m) | corr EX | corr BL700 |
|---|---|---|---|
| 1000 | 10.9 | 0.374 | 0.905 |
| 1000-925 | 19.5 | 0.504 | 0.976 |
| 1000-850 | 21.0 | 0.588 | 0.984 |
| 1000-700 (BL) | 19.2 | 0.604 | 1.000 |
| 1000-500 | 16.4 | 0.533 | 0.945 |
| 1000-50 (EX) | 25.3 | 1.000 | 0.604 |

讀法：淺層家族（925/850/700/500）彼此高度一致（corr BL700 0.945-0.984），
但**全柱 EX 與它們只有 ~0.60 相關**——加了內部/高層加熱就改變了 FCNv2 的 500z 反應，
不像 Pangu 那樣「只由邊界值決定」。對照 Pangu 24h：corr(EX,BL700)=0.972 @day12（且全程 0.9-1.0）。
FCNv2 是隨振幅成長才發散（day1 還有 0.665，day9 掉到 0.48）——**是演化出來的動力差異，
不是 step-1 manifold shock**。平滑 5 格幾乎不變（0.488 vs 0.490），所以低相關是真訊號不是格點雜訊。
（FCNv2 場有輕微格點 speckle，是 SFNO 輸出的固有特徵。）

→ 這是全文「兩個學到的算子編碼了不同動力」最乾淨的單一證據，呼應 §3.5/§4。

### 待辦（B14 一跑完就做）

B14（Pangu 6h）是控制組：若它像 B13 一樣維持等價（預期如此），就證明 FCNv2 的破功是**模式**差異
而非 6h 算子差異。B14 ~1.75 min/步、CPU、約 4 小時（Pangu ONNX 只能 CPU）。
一跑完 → 算 stats + 畫圖 + 把 B14/B15 兩段寫進 §B.6 + 同步 AllInOne.md + rebuild。
草稿在 scratchpad `B6_extension_draft.md`。

### B14 結果（Pangu 6h，控制組）—— 等價性維持，證明 FCNv2 破功是模式差異

day 12、0.5 K/day：

| 加熱層 | max\|z500\| (m) | corr EX | corr BL700 |
|---|---|---|---|
| 1000 | 200.8 | 0.906 | 0.836 |
| 1000-925 | 137.8 | 0.972 | 0.946 |
| 1000-850 | 115.4 | 0.982 | 0.979 |
| 1000-700 (BL) | 116.0 | 0.972 | 1.000 |
| 1000-500 | 126.9 | 0.986 | 0.972 |
| 1000-50 (EX) | 115.6 | 1.000 | 0.972 |

corr(EX,BL700)=0.972，與 Pangu 24h（B13，0.972）**完全一樣**：換算子時間步不影響等價性。
只有「只加熱 1000 單層」異常——6h 下更誇張（200.8 m、比其他層大、噪、corr 掉到 0.906/0.836），
是 B13 就有的單層離散化極限 + §3.6 的 land-anchored 高頻雜訊疊加。925 以上都乾淨維持等價。

公平的振幅對照（都是 6h）：Pangu EX 115.6 m vs FCNv2 EX 25.3 m → FCNv2 約弱 4.6 倍。

**三張圖結論**：Pangu（24h 與 6h 都）遵守外部模態投影等價；FCNv2 不遵守。→ 模式差異，非算子差異。

### ✅ 全部完成

- B14/B15 兩段已寫進 §B.6（接在 B13 caption 之後）；兩張圖已嵌入。
- 正文 results.md + AllInOne.md 的 B.6 指標句已補「Pangu 兩算子皆遵守、FCNv2 不遵守」一句。
  ⚠ 我把「這是全文兩算子動力不同最乾淨的證據」放在附錄 B.6，並在正文加了指標句；
    要不要把這個結果升級到正文 §3.4/§4 主線，是你的編輯決定（我沒擅自搬）。
- appendix.md 與 AllInOne.md 已同步（附錄 script 重貼、正文逐 byte 相同）；連號 B1–B15、C1、D1–D7。
- jupyter-book build 成功（7 個警告全是既有的 ```說明 fence lexer 警告，與本次無關）。
- 新腳本：`run_bl_depth_fcnv2.py`；`run_bl_depth.py`/`plot_bl_depth.py`/stats 皆支援 pangu24/pangu6/fcnv2。
  h5：`bldepth6h_*`（B14）、`bldepthfcnv2_*`（B15）各 6 檔於 paper_heating/output/。

### ⚠ 仍待你決定（沿用前一輪）：§3.6 的「ζ′ ≈ 101 vs 89」

6h run 的 peak 追蹤框最大值常落在中美洲外海（非帶子上）；§3.6 那句比較基礎要不要改，等你指示。

---

## 2026-07-24 第三輪：SFC 加熱階、0.1 K/day 補齊、以及眼睛追蹤

### B13/B14/B15：加上「2 m 地面溫度」階，B14/B15 補 0.1 K/day

三張階梯現在都是 **7 列 × 2 欄**（2 m / 1000 / 1000-925 / 1000-850 / 1000-700 /
1000-500 / 1000-50，× 0.1 與 0.5 K/day）。每格右下角加標
`max = |z'_500|`（北太平洋盒 20-60N,150-230E），這樣即使整格低於一條等值線也還量得出來。

**Pangu 24h（Fig. B13）**——最重要的新結果：

| 加熱層 | max\|z'500\| 0.1 / 0.5 | corr EX |
|---|---|---|
| 2 m (surface) | 8.0 / 56.3 | **0.97 / 0.96** |
| 1000 | 11.5 / 95.5 | 0.90 / 0.93 |
| 1000-925 | 23.2 / 118.6 | 0.99 / 0.99 |
| 1000-50 (EX) | 23.7 / 122.7 | 1.00 / 1.00 |

**只加熱 2 m 溫度、任何一層都沒給柱熱量，Pangu 仍重現全柱的型態（corr 0.96-0.97），
振幅約 EX 的 45%。** 這是投影論證的極限形式。反而「只加熱 1000 單層」最差
(0.90/0.93)——上下鄰居都比它好，是單層離散化極限；2 m 之所以沒這問題，因為它
**就是邊界**，不是貼著邊界的薄片。

**FCNv2（Fig. B15）**——破裂隨振幅變大：

| amp | corr(EX,BL700) | 邊界族內部一致性 |
|---|---|---|
| 0.1 K/day | 0.83 | 0.92-0.97 |
| 0.5 K/day | 0.60 | 0.90-0.98 |

即：邊界族在兩個振幅下都彼此一致，但 EX 隨振幅放大而逐漸偏離 → 與「day1 corr 0.67
→ day9 0.5」的逐日圖像一致，是**演化出來的動力差異，不是 manifold shock**。
另：0.1 K/day 整欄 < 10 m（~5 m，Pangu 同強迫 24 m），所以左欄幾乎空白——
振幅落差本身就是結果，caption 已寫明。

**Pangu 6h（Fig. B14）** corr 仍 ≥0.95（925 以上），但 day12 已進入非線性飽和：
EX 在 0.1 是 136 m、0.5 是 116 m（幾乎不隨振幅變）→ 這個算子只能看 pattern
correlation，不能比振幅。caption 已註明。

### 眼睛追蹤：pangu6 / DJF / step3（你標的三個檔）

工具在 `paper/FTR/check_vorticity_location/`：`plot_vort_filmstrip.py --eye_file`
會把標記 snap 到附近 ζ' 極大、重畫同一張 filmstrip（`*_filmstrip_marked.png`）
並輸出 `*_snapped.csv`；沒標的日子退回自動 band max（空心三角）。
`plot_tracked_timeseries.py` 再畫成 Fig-4b 式雙panel。

**§3.6 的 101 不是假的，我先前判斷錯了。** 加熱中心 195E、σ_lon=65°，
252E 距中心 0.88σ，**正在帶子上**，是 138E 那顆的鏡像。6h run 確實長出四顆渦旋
（day 11-12），只是排法不同：

| | day 12 渦旋經度 | peak ζ' | peak TCWV' |
|---|---|---|---|
| 24h | 147, 161, 173, 188 E | 89.4 | 45.8 |
| 6h | 138, 155 E ＋ 241, 252 E | 101.4 | 73.6 |

6h 是**兩側各一對**、中心 195E 留下未破裂的絲狀波列；東邊那對比西邊早約 3 天。
§3.6 已改寫（刪掉「never emerges as cleanly」）。

**DJF（Fig. 5）**：確實只有一顆，145-155E/15-19N，day 9 峰值 13.5 後在 11-13 打平，
和正文引的 band-max ~14 一致。所以不是「never organizes」，是**不再繁殖成鏈**。已改。

**step 3（Fig. 7）**：水氣種子單獨釋放，長出**和標準run 幾乎同經度的四顆**
（day13：149/170/192/210E vs 標準 147/165-173/191/211E），峰值 71.3。
這比原文「a vigorous vortex response」強得多，§3.5 已補寫。

⚠ pangu6 有兩個孤立、近乎零的標記可能是誤點：day 4 label 1（ζ'=0.45 @200E,40N）、
day 9 label 5（ζ'=1.25 @194E,33N）。若非本意，從 md 刪掉重跑即可。

### 尚未處理

- §3.6 的**水氣**面（TCWV' 74 vs 46）——你說「先確定渦度我們再進一步討論」，等你。
- 這三張 tracked timeseries 目前只放在 FTR/，還沒決定要不要進正文/附錄。

### 2026-07-24 追加：跟著渦旋走的 T′₈₅₀ / TCWV′ 三張圖

`plot_vort_filmstrip.py` 現在會一併記錄 `t850`（`layout.temperature_at(st, 850)`），
csv 多一欄。**溫度和水氣都是在「渦度極大值定義的中心」讀的**，所以三條曲線指同一個
移動點，不是三個各自獨立的極大值——這點對詮釋很重要。
`plot_tracked_timeseries.py --fields t850 tcwv` 畫圖。

| 圖 | run | 放哪 |
|---|---|---|
| Fig. B10 | DJF 24h | B.3 季節對照，接在 B9 之後 |
| Fig. B17 | step 3 水氣種子 | 新增 §B.7 |
| Fig. D7 | Pangu 6h | 附錄 D 末，新增小節 |

⚠ 因為插了 B10，**原 B10–B15 全部往後挪成 B11–B16**；正文 Fig. B11/B12 → B12/B13，
「Appendix B.4–B.6」→「B.4–B.7」。appendix.md / results.md / AllInOne.md 都改了，
最終編號 A1–A3、B1–B17、C1、D1–D7，兩份檔案逐圖一致。

**共同結論**（四個手動追蹤的 run 都算了）：

| run | corr(T′,TCWV′) | kg m⁻² / K |
|---|---|---|
| headline JAS 24h | 0.83 | 5.6 |
| step 3 | 0.87 | 5.8 |
| JAS 6h | 0.86 | 6.9 |
| DJF 24h | 0.88 | 2.9 |

暖心與濕心是同一個東西，跨季節、跨算子時間步、跨「持續強迫 vs 只給種子」都成立。
變的只有換匯率：冬天的渦旋暖得差不多，但每 K 只換到不到一半的水氣（較冷較乾的柱）。

6h vs 24h 的振幅膨脹也定量了：渦旋中心 T′ 8.9 vs 5.6 K、TCWV′ 74 vs 46，**兩個場都是
1.6 倍** → 膨脹是由渦旋本身帶的，不是瀰漫的背景過量，且暖心濕心同比例放大。
