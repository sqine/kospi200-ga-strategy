# kospi200-ga-strategy

**A technical trading rule for KOSPI 200 futures, tuned with a genetic algorithm: an exact port of the original Excel model, a fix for its look-ahead execution, and a train/validation test showing how much of the in-sample return was overfitting.**

The original (Investment Engineering, fall 2025) was an Excel workbook: MFI and Bollinger Band signals, ten parameters optimized with Excel Solver's evolutionary engine. This repository ports the formulas to Python, **reproduces the Excel result row by row**, then asks two questions the original did not: what happens with realistic execution and costs, and do parameters found on one period work on the next? Every number below comes from `notebooks/ga_kospi200.ipynb` and is saved in `results/`.

## At a glance

| Step | Method | Result |
|---|---|---|
| Reproduce | Excel Solver formulas ported to Python (signals, staged buys and sells, P&L / required cash) | Every row matches Excel: **+31.63%**, 18 buys and 18 sells (buy and hold +7.68%) |
| Fix execution | Same-day close (signal and fill on the same bar) → next-day open; one-way cost 0 – 0.05% | +31.63% → +28.98% at 0.01% cost. With only 36 trades, costs barely matter |
| Optimize | Genetic algorithm (population 60, 80 generations, 5 seeds) over 10 parameters | Re-optimizing on the full period gives +43.98% – +54.97%: in-sample return rises with search effort |
| Validate | Train 2023-11 – 2024-10 (244 days), validate 2024-11 – 2025-04 (121 days) | Corrected setting: train +29.50% → validation +3.70% on average. Rank correlation train vs validation **−0.4** (original setting −0.7). The best training solution lost 4.61% |

**Takeaway:** the Excel result is real arithmetic but an in-sample number. Parameters that fit the training window best did worst afterwards, and the five seeds land on very different parameter sets. The rule has some edge over a flat market in this one validation window, but it is not a stable, tradable strategy.

## 1. Problem

Trading KOSPI 200 futures daily: which indicator conditions and position sizes maximize return? The objective is the one in the original workbook: **end-of-period P&L divided by cumulative cash required**.

## 2. Data

| Item | Detail |
|---|---|
| Trading price | `Price` (close) and `Open` columns of the assignment's "KOSPI 200 Future" sheet |
| Indicators | MFI(14), Bollinger Band (20 days, 2σ, population std) width and %B, computed from KOSPI index OHLCV. Recomputed values match the workbook (BB error below 10⁻¹²) |
| Period | 2023-11-01 – 2025-04-30, 365 trading days |

The Excel workbook is not committed. `scripts/extract_ga_excel.py` builds `data/raw/ga_kospi200.csv` from it.

## 3. Method

| Component | Choice | Why |
|---|---|---|
| Signal | Four conditions: MFI ≤ upper bound, MFI ≥ lower bound, lower bound ≤ BB width ≤ 1, %B ≥ lower bound. A buy signal fires when at least N hold | Adds a volume-based indicator (MFI) to a price-based one (Bollinger) so flows count; avoids relying on one indicator |
| Persistence | Trade only when the same signal holds K days in a row | Filters one-day noise |
| Sizing | First buy, additional buy, first sell and additional sell quantities are parameters | Allows scaling in and out while a signal persists |
| Optimizer | Real-coded GA: tournament selection, uniform crossover, Gaussian mutation; population 60, 80 generations, 5 seeds | 10 mixed integer and real parameters and a step-shaped objective rule out gradient methods |

**Original vs corrected setting**

| | Original (Excel) | Corrected (added here) |
|---|---|---|
| Execution | Close of the day the signal is computed | Next trading day's open |
| Transaction cost | 0 | 0.01% one way (assumed; 0 – 0.05% tested) |

The original computes indicators from the day's close and fills at that same close, which cannot be done in practice. The corrected setting fills at the next open.

**Expected before running**
- The optimized rule beats buy and hold over the same period.
- Delaying execution by a day and adding costs lowers the return.
- Since the original optimized and evaluated on the same period, results on unseen data should be weaker.

## 4. Results

### 4-1. Excel reproduction

The Python port matches the workbook's trades, P&L and return **on every row** (`tests/test_excel_match.py`). P&L 533.31 points over required cash 1,686.04 = **+31.63%**, with 18 buys and 18 sells and a maximum position of one contract. Buy and hold over the same period: +7.68%.

### 4-2. Execution and cost sensitivity (Excel solution, full period, `results/execution_cost_sensitivity.csv`)

| One-way cost | Same-day close | Next-day open |
|---|---|---|
| 0.00% | +31.63% | +29.38% |
| 0.01% | +31.22% | +28.98% |
| 0.03% | +30.40% | +28.17% |
| 0.05% | +29.59% | +27.37% |

Moving the fill to the next open costs 2.25 points, and each additional 0.01% of one-way cost takes 0.40 – 0.41 points off. The cost effect is small because the rule trades only 36 times in 365 days.

### 4-3. Performance table (`results/summary.md`)

| Metric | Excel solution, original setting, full period (in-sample) | Excel solution, corrected setting, full period (in-sample) | Best training solution (seed 2), corrected setting, validation (out-of-sample) |
|---|---|---|---|
| Return (P&L / required cash) | +31.63% | +28.98% | −4.61% |
| Annualized return | +20.96% | +19.26% | - |
| Annualized volatility | 10.21% | 10.34% | 16.04% |
| Sharpe (rf = 0) | 1.91 | 1.76 | −0.54 |
| Max drawdown | −4.77% | −6.84% | −15.66% |
| Calmar | 4.40 | 2.81 | - |
| Share of days with positive P&L | 16.48% | 18.68% | 39.17% |
| Trades | 36 | 36 | 16 |
| Period | 2023-11-01 – 2025-04-30 | 2023-11-01 – 2025-04-30 | 2024-11-01 – 2025-04-30 |

The validation window is under a year, so annualized return and Calmar are not reported. The rule is flat most days, which is why the share of positive days is low.

### 4-4. Re-optimizing on the full period (`results/insample_rerun.csv`)

| Solution | Full-period return (original setting) |
|---|---|
| Excel Solver solution | +31.63% |
| GA seed 0 | +44.35% |
| GA seed 1 | +43.98% |
| GA seed 2 | +47.90% |
| GA seed 3 | +53.81% |
| GA seed 4 | +54.97% |

A more thorough search finds +43.98% to +54.97% on the same data. In-sample return measures search effort as much as strategy quality.

### 4-5. Train / validation split (`results/walkforward.csv`, `results/walkforward_summary.csv`)

Train 2023-11-01 – 2024-10-31 (244 days), validation 2024-11-01 – 2025-04-30 (121 days). Each GA seed is optimized on the training window only.

| Setting | Solution | Train return | Validation return | Validation Sharpe | Validation MDD | Validation buys |
|---|---|---|---|---|---|---|
| Original | seed 0 | +29.92% | +11.90% | 1.67 | −7.67% | 3 |
| Original | seed 1 | +42.54% | +3.24% | 0.51 | −11.31% | 5 |
| Original | seed 2 | +32.67% | +7.59% | 1.10 | −11.13% | 4 |
| Original | seed 3 | +23.85% | +3.94% | 0.50 | −10.53% | 4 |
| Original | seed 4 | +47.14% | −1.19% | −0.16 | −6.59% | 7 |
| Corrected | seed 0 | +29.83% | +6.77% | 0.99 | −12.10% | 4 |
| Corrected | seed 1 | +28.86% | +7.36% | 1.18 | −7.79% | 3 |
| Corrected | seed 2 | +38.18% | −4.61% | −0.54 | −15.66% | 6 |
| Corrected | seed 3 | +24.46% | −0.36% | −0.06 | −5.96% | 2 |
| Corrected | seed 4 | +26.19% | +9.35% | 1.05 | −8.84% | 3 |
| Original | Excel Solver solution* | +22.53% | +8.95% | 1.46 | −5.72% | 4 |
| Corrected | Excel Solver solution* | +21.94% | +6.72% | 1.15 | −7.96% | 4 |
| - | Buy and hold | +8.15% | +0.35% | - | - | 1 |

\* The Excel solution was found on the full period, so its validation figure is **not** out-of-sample.

| Summary over 5 seeds | Original setting | Corrected setting |
|---|---|---|
| Mean train return | +35.22% | +29.50% |
| Mean validation return | +5.10% | +3.70% |
| Validation range | −1.19% to +11.90% | −4.61% to +9.35% |
| Seeds positive in validation | 4 / 5 | 3 / 5 |
| Seeds beating buy and hold in validation | 4 / 5 | 3 / 5 |
| Spearman rank correlation, train vs validation | −0.7 | −0.4 |

- **Fitting harder made it worse.** In both settings the seed with the highest training return had the lowest validation return (−1.19% original, −4.61% corrected), and the rank correlation is negative.
- **Validation returns are small and based on few trades.** Two to seven buys per seed in 121 days; one trade more or less changes the result.
- **There is some edge in this window.** The seed average (+5.10%, +3.70%) beat buy and hold (+0.35%) over a flat validation period. One window is not enough to call it reliable.

### 4-6. Parameter stability (`results/params.csv`, `results/params_spread.csv`)

| Parameter | Excel solution | Corrected setting, min across 5 seeds | Max across 5 seeds |
|---|---|---|---|
| MFI lower bound | 32.4 | 20.0 | 87.6 |
| MFI upper bound | 50.1 | 51.5 | 70.2 |
| BB width lower bound | 0.117 | 0.017 | 0.200 |
| %B lower bound | 0.216 | −0.200 | 0.421 |
| First buy quantity | 1 | 2 | 20 |
| First sell quantity | 1 | 1 | 18 |
| Additional sell quantity | 1 | 2 | 9 |
| Persistence K (days) | 2 | 2 | 5 |
| Conditions required N | 3 | 2 | 3 |

Seeds with similar training returns use very different rules (MFI lower bound from 20 to 88, sizing from 2 to 20 contracts). The objective surface is flat and noisy; there is no single well-identified optimum to trust.

![overview](results/figures/overview.png)

## 5. Limitations

- **Overfitting.** Ten parameters on 365 days and 18 round trips. Train and validation ranks are negatively correlated.
- **One validation split.** A single 121-day window. A rolling walk-forward over a longer history would be needed for a real conclusion.
- **Indicator and traded instrument differ.** Indicators use the KOSPI index; trades use the sheet's futures `Price` column.
- **No futures mechanics.** No contract multiplier, margin, roll or slippage; the 0.01% cost is assumed. The return denominator follows the Excel definition (cumulative required cash), not margin capital.
- **Long only.** The rule buys and then exits; it never shorts, although futures allow it.

## 6. Reproduce

```bash
pip install -r requirements.txt
python scripts/extract_ga_excel.py <strategy_workbook.xlsx>   # writes data/raw/ga_kospi200.csv
bash scripts/run_all.sh                                       # 10 tests, then execute the notebook, refreshing results/
```

Settings (execution mode, cost, train/validation boundary, GA generations and seeds) are in [`configs/base.yaml`](configs/base.yaml).
