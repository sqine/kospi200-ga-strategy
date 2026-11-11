from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

SETUP = r'''import sys, yaml
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.width", 200)
from ga_strategy import ga as GA
from ga_strategy import metrics as M
C = yaml.safe_load(open(ROOT / "configs/base.yaml"))
RES = ROOT / "results"; (RES / "figures").mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / C["data_file"], parse_dates=["date"])
ORIG, CORR = C["original"], C["corrected"]
print(df.date.min().date(), "~", df.date.max().date(), len(df), "거래일")'''


def cells():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    return [
        md("""# KOSPI200 선물 매매 규칙 + 유전 알고리즘

1. 엑셀 원본 결과를 Python으로 재현한다.
2. 원본의 두 가지 가정(당일 종가 체결, 비용 0)을 바꾸면 결과가 어떻게 달라지는지 본다.
3. 학습 구간에서 찾은 해가 검증 구간에서도 통하는지 본다(원본 설정·보정 설정 각각)."""),
        code(SETUP),
        md("## 1. 엑셀 결과 재현 (원본 설정: 당일 종가 체결, 비용 0)"),
        code(r'''res = GA.simulate(df, GA.EXCEL_SOLUTION)
match = {c: bool(np.allclose(res[a], df[b])) for c, a, b in [("매매", "trade", "xl_trade"), ("손익", "pnl", "xl_pnl"), ("수익률", "return_rate", "xl_return_rate")]}
ev0 = GA.evaluate(df, GA.EXCEL_SOLUTION, **ORIG)
bh = df.price.iloc[-1] / df.price.iloc[0] - 1
print("엑셀과 행 단위 일치:", match)
print(f"손익 {ev0['pnl']:.2f}pt | 필요 현금 {ev0['needed_cash']:.2f} | 수익률 {ev0['return_rate']:.2%} | 매수 {ev0['n_buys']}회 매도 {ev0['n_sells']}회 | 최대 보유 {ev0['max_position']:.0f}")
print(f"같은 기간 단순 보유: {bh:+.2%}")'''),
        md("## 2. 체결 시점·비용 민감도 (엑셀 해 고정, 전체 기간)"),
        code(r'''rows = []
for ex in ["same_close", "next_open"]:
    for c in C["cost_grid"]:
        e = GA.evaluate(df, GA.EXCEL_SOLUTION, execution=ex, cost=c)
        rows.append({"체결": {"same_close": "당일 종가", "next_open": "다음 날 시가"}[ex], "편도 비용": c, "수익률": e["return_rate"], "매수 횟수": e["n_buys"]})
sens = pd.DataFrame(rows)
sens.to_csv(RES / "execution_cost_sensitivity.csv", index=False)
sens.style.format({"편도 비용": "{:.2%}", "수익률": "{:+.2%}"})'''),
        md("## 3. 같은 GA를 전체 기간에 다시 돌리면 (인샘플)"),
        code(r'''full = {}
for s in C["seeds"]:
    full[s] = GA.optimize(df, pop=C["population"], gens=C["generations"], seed=s, **ORIG)
full_tbl = pd.Series({f"seed {s}": v[1] for s, v in full.items()} | {"엑셀 Solver 해": ev0["return_rate"]}).to_frame("전체 기간 수익률(원본 설정)")
full_tbl.to_csv(RES / "insample_rerun.csv")
full_tbl.style.format("{:+.2%}")'''),
        md("## 4. 학습/검증 분리 (워크포워드 1회)"),
        code(r'''cut = pd.Timestamp(C["train_end"])
tr, te = df[df.date <= cut].reset_index(drop=True), df[df.date > cut].reset_index(drop=True)
print(f"학습 {tr.date.min().date()}~{tr.date.max().date()} ({len(tr)}일) | 검증 {te.date.min().date()}~{te.date.max().date()} ({len(te)}일)")
rows, params, best = [], {"엑셀 Solver 해": GA.EXCEL_SOLUTION}, {}
for label, setting in [("원본 설정", ORIG), ("보정 설정", CORR)]:
    for s in C["seeds"]:
        p, f_tr, _ = GA.optimize(tr, pop=C["population"], gens=C["generations"], seed=s, **setting)
        e = GA.evaluate(te, p, **setting)
        params[f"{label} seed {s}"] = p
        rows.append({"설정": label, "해": f"seed {s}", "학습 수익률": f_tr, "검증 수익률": e["return_rate"], "검증 매수 횟수": e["n_buys"]})
    x_tr, x_te = GA.evaluate(tr, GA.EXCEL_SOLUTION, **setting), GA.evaluate(te, GA.EXCEL_SOLUTION, **setting)
    rows.append({"설정": label, "해": "엑셀 Solver 해", "학습 수익률": x_tr["return_rate"], "검증 수익률": x_te["return_rate"], "검증 매수 횟수": x_te["n_buys"]})
rows.append({"설정": "-", "해": "단순 보유", "학습 수익률": tr.price.iloc[-1] / tr.price.iloc[0] - 1, "검증 수익률": te.price.iloc[-1] / te.price.iloc[0] - 1, "검증 매수 횟수": 1})
wf = pd.DataFrame(rows)
wf.to_csv(RES / "walkforward.csv", index=False); GA.params_table(params).to_csv(RES / "params.csv")
g = wf[wf["해"].str.startswith("seed")].groupby("설정")
print(g[["학습 수익률", "검증 수익률"]].mean().map("{:+.2%}".format))
print("학습-검증 순위상관:", {k: round(float(x["학습 수익률"].corr(x["검증 수익률"], method="spearman")), 2) for k, x in g})
wf.style.format({"학습 수익률": "{:+.2%}", "검증 수익률": "{:+.2%}"})'''),
        md("## 5. 성과표"),
        code(r'''def col(e, d):
    s = M.summary(e["daily_returns"].iloc[1:].reset_index(drop=True), C["periods_per_year"], min_periods_for_annualized=252,
                  n_trades=e["n_buys"] + e["n_sells"])
    s["수익률(엑셀 정의: 손익/필요현금)"] = e["return_rate"]
    s["평가 기간"] = f"{d.date.min().date()} ~ {d.date.max().date()}"
    return s
seeds_c = wf[(wf["설정"] == "보정 설정") & wf["해"].str.startswith("seed")]
best_c = seeds_c.loc[seeds_c["학습 수익률"].idxmax(), "해"]
tbl = {
    "엑셀 해 · 원본 설정 · 전체(인샘플)": col(ev0, df),
    "엑셀 해 · 보정 설정 · 전체(인샘플)": col(GA.evaluate(df, GA.EXCEL_SOLUTION, **CORR), df),
    f"학습 최적해({best_c}) · 보정 설정 · 검증(아웃샘플)": col(GA.evaluate(te, params[f"보정 설정 {best_c}"], **CORR), te),
}
md_t = M.to_markdown(tbl)
(RES / "summary.md").write_text(md_t + "\n"); print(md_t)'''),
        md("## 6. 그림"),
        code(r'''fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ex, lab in [(ORIG, "엑셀 해 · 원본 설정"), (CORR, "엑셀 해 · 보정 설정")]:
    e = GA.evaluate(df, GA.EXCEL_SOLUTION, **ex)
    axes[0].plot(df.date, e["result"]["pnl"] / e["needed_cash"], label=lab)
axes[0].plot(df.date, df.price / df.price.iloc[0] - 1, label="단순 보유", alpha=.6)
axes[0].axvline(cut, color="gray", ls="--", lw=1); axes[0].set_title("손익/필요현금 (점선 이후 = 검증 구간)")
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
for lab, mk in [("원본 설정", "o"), ("보정 설정", "s")]:
    d = wf[(wf["설정"] == lab) & wf["해"].str.startswith("seed")]
    axes[1].scatter(d["학습 수익률"], d["검증 수익률"], marker=mk, label=lab)
axes[1].axhline(wf.loc[wf["해"] == "단순 보유", "검증 수익률"].iloc[0], color="gray", ls=":", label="검증 구간 단순 보유")
axes[1].set_xlabel("학습 수익률"); axes[1].set_ylabel("검증 수익률"); axes[1].set_title("학습 vs 검증 (GA seed 5개)")
for a in (axes[1].xaxis, axes[1].yaxis): a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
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
