import json
import numpy as np, pandas as pd
def fmt(r, m): return f"{r[m]:.2f} [{r[m+'_lo']:.2f}, {r[m+'_hi']:.2f}]" if m in r and not pd.isna(r[m]) else "-"
def to_latex(summ, metrics=("hit@3", "mrr", "f1", "contains", "abstain_acc")):
    cols = "l" + "c" * len(metrics)
    lines = [r"\begin{tabular}{%s}" % cols, r"\hline", "Config & " + " & ".join(m.replace("_", r"\_").replace("@", "@") for m in metrics) + r" \\ \hline"]
    for _, r in summ.iterrows():
        lines.append(r["label"].replace("_", r"\_").replace("|", "/").replace("%", r"\%") + " & " + " & ".join(fmt(r, m) for m in metrics) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]; return "\n".join(lines)
def figures(d, summ):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (d / "figs").mkdir(exist_ok=True)
    mets = [m for m in ("hit@3", "f1", "contains", "abstain_acc") if m in summ]
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(summ) * len(mets)), 4)); w = 0.8 / len(mets); x = np.arange(len(summ))
    for j, m in enumerate(mets):
        ax.bar(x + j * w, summ[m], w, yerr=[summ[m] - summ[m + "_lo"], summ[m + "_hi"] - summ[m]], label=m, capsize=2)
    ax.set_xticks(x + w * (len(mets) - 1) / 2); ax.set_xticklabels(summ.label, rotation=60, ha="right", fontsize=7); ax.set_ylabel("score (mean, 95% bootstrap CI)"); ax.legend(); fig.tight_layout()
    fig.savefig(d / "figs" / "metrics.png", dpi=150); fig.savefig(d / "figs" / "metrics.pdf"); plt.close(fig)
def write_exports(d, df, summ, sig, manifest):
    (d / "tables").mkdir(exist_ok=True); (d / "tables" / "summary.tex").write_text(to_latex(summ)); figures(d, summ)
