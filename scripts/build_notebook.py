from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

SETUP = r'''import sys, yaml
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200)
from ga_strategy import ga as GA
from ga_strategy import metrics as M
C = yaml.safe_load(open(ROOT / "configs/base.yaml"))
RES = ROOT / "results"; (RES / "figures").mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / C["data_file"], parse_dates=["date"])
ORIG, CORR = C["original"], C["corrected"]
print(df.date.min().date(), "–", df.date.max().date(), len(df), "trading days")'''


def cells():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    return [
        md("""# KOSPI 200 futures trading rule + genetic algorithm

1. Reproduce the original Excel result in Python.
2. Change the two original assumptions (same-day close execution, zero cost) and see what moves.
3. Check whether parameters found on a training window still work on a later validation window (original and corrected settings)."""),
        code(SETUP),
        md("## 1. Reproducing Excel (original setting: same-day close, no cost)"),
        code(r'''res = GA.simulate(df, GA.EXCEL_SOLUTION)
match = {c: bool(np.allclose(res[a], df[b])) for c, a, b in [("trades", "trade", "xl_trade"), ("pnl", "pnl", "xl_pnl"), ("return", "return_rate", "xl_return_rate")]}
ev0 = GA.evaluate(df, GA.EXCEL_SOLUTION, **ORIG)
bh = df.price.iloc[-1] / df.price.iloc[0] - 1
print("row-by-row match with Excel:", match)
print(f"P&L {ev0['pnl']:.2f} pt | required cash {ev0['needed_cash']:.2f} | return {ev0['return_rate']:.2%} | buys {ev0['n_buys']} sells {ev0['n_sells']} | max position {ev0['max_position']:.0f}")
print(f"buy and hold, same period: {bh:+.2%}")'''),
        md("## 2. Execution timing and cost sensitivity (Excel solution, full period)"),
        code(r'''rows = []
for ex in ["same_close", "next_open"]:
    for c in C["cost_grid"]:
        e = GA.evaluate(df, GA.EXCEL_SOLUTION, execution=ex, cost=c)
        rows.append({"execution": {"same_close": "same-day close", "next_open": "next-day open"}[ex], "cost_one_way": c, "return": e["return_rate"], "buys": e["n_buys"]})
sens = pd.DataFrame(rows)
sens.to_csv(RES / "execution_cost_sensitivity.csv", index=False)
sens.style.format({"cost_one_way": "{:.2%}", "return": "{:+.2%}"})'''),
        md("## 3. Re-running the same GA on the full period (in-sample)"),
        code(r'''full = {}
for s in C["seeds"]:
    full[s] = GA.optimize(df, pop=C["population"], gens=C["generations"], seed=s, **ORIG)
full_tbl = pd.Series({f"seed {s}": v[1] for s, v in full.items()} | {"Excel Solver solution": ev0["return_rate"]}).to_frame("full_period_return_original_setting")
full_tbl.to_csv(RES / "insample_rerun.csv")
full_tbl.style.format("{:+.2%}")'''),
        md("## 4. Train / validation split (one walk-forward step)"),
        code(r'''cut = pd.Timestamp(C["train_end"])
tr, te = df[df.date <= cut].reset_index(drop=True), df[df.date > cut].reset_index(drop=True)
print(f"train {tr.date.min().date()} – {tr.date.max().date()} ({len(tr)} days) | validation {te.date.min().date()} – {te.date.max().date()} ({len(te)} days)")
def test_stats(e):
    r = e["daily_returns"].iloc[1:].reset_index(drop=True)
    return {"validation_sharpe": M.sharpe(r, C["periods_per_year"]), "validation_mdd": M.max_drawdown(r)}
rows, params = [], {"Excel Solver solution": GA.EXCEL_SOLUTION}
for label, setting in [("original", ORIG), ("corrected", CORR)]:
    for s in C["seeds"]:
        p, f_tr, _ = GA.optimize(tr, pop=C["population"], gens=C["generations"], seed=s, **setting)
        e = GA.evaluate(te, p, **setting)
        params[f"{label} seed {s}"] = p
        rows.append({"setting": label, "solution": f"seed {s}", "train_return": f_tr, "validation_return": e["return_rate"],
                     "validation_buys": e["n_buys"], **test_stats(e)})
    x_tr, x_te = GA.evaluate(tr, GA.EXCEL_SOLUTION, **setting), GA.evaluate(te, GA.EXCEL_SOLUTION, **setting)
    rows.append({"setting": label, "solution": "Excel Solver solution", "train_return": x_tr["return_rate"], "validation_return": x_te["return_rate"],
                 "validation_buys": x_te["n_buys"], **test_stats(x_te)})
rows.append({"setting": "-", "solution": "buy and hold", "train_return": tr.price.iloc[-1] / tr.price.iloc[0] - 1,
             "validation_return": te.price.iloc[-1] / te.price.iloc[0] - 1, "validation_buys": 1})
wf = pd.DataFrame(rows)
wf.to_csv(RES / "walkforward.csv", index=False)
ptab = GA.params_table(params); ptab.to_csv(RES / "params.csv")
g = wf[wf["solution"].str.startswith("seed")].groupby("setting")
agg = g.agg(train_mean=("train_return", "mean"), validation_mean=("validation_return", "mean"),
            validation_min=("validation_return", "min"), validation_max=("validation_return", "max"),
            n_validation_positive=("validation_return", lambda x: int((x > 0).sum())),
            n_beat_buy_and_hold=("validation_return", lambda x: int((x > wf.loc[wf["solution"] == "buy and hold", "validation_return"].iloc[0]).sum())))
agg["spearman_train_vs_validation"] = [float(x["train_return"].corr(x["validation_return"], method="spearman")) for _, x in g]
agg.to_csv(RES / "walkforward_summary.csv")
display(agg.round(4))
wf.style.format({"train_return": "{:+.2%}", "validation_return": "{:+.2%}", "validation_sharpe": "{:.2f}", "validation_mdd": "{:+.2%}"})'''),
        md("## 5. Parameter stability across seeds"),
        code(r'''pc = ptab[[c for c in ptab.columns if c.startswith("corrected")]]
spread = pd.DataFrame({"excel_solution": ptab["Excel Solver solution"], "corrected_min": pc.min(axis=1), "corrected_max": pc.max(axis=1)})
spread.to_csv(RES / "params_spread.csv")
spread.round(3)'''),
        md("## 6. Performance table"),
        code(r'''def col(e, d):
    s = M.summary(e["daily_returns"].iloc[1:].reset_index(drop=True), C["periods_per_year"], min_periods_for_annualized=252,
                  n_trades=e["n_buys"] + e["n_sells"])
    s["Return (Excel definition: P&L / required cash)"] = e["return_rate"]
    s["Evaluation period"] = f"{d.date.min().date()} – {d.date.max().date()}"
    return s
seeds_c = wf[(wf["setting"] == "corrected") & wf["solution"].str.startswith("seed")]
best_c = seeds_c.loc[seeds_c["train_return"].idxmax(), "solution"]
tbl = {
    "Excel solution, original setting, full period (in-sample)": col(ev0, df),
    "Excel solution, corrected setting, full period (in-sample)": col(GA.evaluate(df, GA.EXCEL_SOLUTION, **CORR), df),
    f"Best training solution ({best_c}), corrected setting, validation (out-of-sample)": col(GA.evaluate(te, params[f"corrected {best_c}"], **CORR), te),
}
md_t = M.to_markdown(tbl)
(RES / "summary.md").write_text(md_t + "\n"); print(md_t)'''),
        md("## 7. Figure"),
        code(r'''fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ex, lab in [(ORIG, "Excel solution, original setting"), (CORR, "Excel solution, corrected setting")]:
    e = GA.evaluate(df, GA.EXCEL_SOLUTION, **ex)
    axes[0].plot(df.date, e["result"]["pnl"] / e["needed_cash"], label=lab)
axes[0].plot(df.date, df.price / df.price.iloc[0] - 1, label="buy and hold", alpha=.6)
axes[0].axvline(cut, color="gray", ls="--", lw=1); axes[0].set_title("P&L / required cash (right of dashed line = validation)")
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
axes[0].tick_params(axis="x", labelrotation=30)
for lab, mk in [("original", "o"), ("corrected", "s")]:
    d = wf[(wf["setting"] == lab) & wf["solution"].str.startswith("seed")]
    axes[1].scatter(d["train_return"], d["validation_return"], marker=mk, label=f"{lab} setting")
axes[1].axhline(wf.loc[wf["solution"] == "buy and hold", "validation_return"].iloc[0], color="gray", ls=":", label="buy and hold, validation")
axes[1].set_xlabel("train return"); axes[1].set_ylabel("validation return"); axes[1].set_title("Train vs validation (5 GA seeds)")
for a in (axes[1].xaxis, axes[1].yaxis): a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(RES / "figures/overview.png", dpi=150); plt.show()'''),
    ]


def main():
    nb = nbf.v4.new_notebook(); nb.cells = cells()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    (ROOT / "notebooks").mkdir(exist_ok=True)
    nbf.write(nb, ROOT / "notebooks" / "ga_kospi200.ipynb")
    print("wrote notebooks/ga_kospi200.ipynb")


if __name__ == "__main__":
    main()
