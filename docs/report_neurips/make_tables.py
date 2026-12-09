"""Writes the LaTeX tables of the report from the CSV files made by the notebook
(notebooks/outputs/) and the per-seed scores of all four models (docs/report_neurips/results/).

    python docs/report_neurips/make_tables.py
"""
import pathlib

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent.parent / "notebooks" / "outputs"
TAB = HERE / "tables"
TAB.mkdir(exist_ok=True)
esc = lambda s: s.replace("_", r"\_")


def cell(mean, spread, bold):
    txt = f"{mean:.3f}" + r"{\scriptsize$\,\pm\,$" + f"{spread:.3f}" + "}"
    return r"\textbf{" + txt + "}" if bold else txt


# Our four models: scores per seed (results/nt_scores_per_seed.csv, selected setting of each task)
seeds = pd.read_csv(HERE / "results" / "nt_scores_per_seed.csv")
OURS = {"GBST-BERT": "full_charna_mlm_ph", "GBST-T++ 2e-3": "full_gbsttpp_lr2e-3_mlm_ph",
        "GBST-T++ 1e-2": "full_gbsttpp_mlm_ph", "Transformer++": "full_llama_mlm_ph"}
stat = seeds.groupby(["task", "model"])[["val", "test"]].agg(["mean", "min", "max", "count"])
assert (stat["test"]["count"] == 10).all() and len(stat) == 72

# Table: NT benchmark, all nine models (paper values from the notebook's CSV files)
m = pd.read_csv(OUT / "nt_means.csv", index_col=0)
r = pd.read_csv(OUT / "nt_ranges.csv", index_col=0)
PAPER = list(m.columns[:5])
for name in ("GBST-BERT", "Transformer++"):          # the per-seed file must reproduce the notebook's values
    for t in m.index:
        assert abs(stat.loc[(t, OURS[name]), ("test", "mean")] - m.loc[t, name]) < 1e-9
for name, run in OURS.items():
    m[name] = [stat.loc[(t, run), ("test", "mean")] for t in m.index]
    r[name] = [stat.loc[(t, run), ("test", "max")] - stat.loc[(t, run), ("test", "min")] for t in m.index]
m, r = m[PAPER + list(OURS)], r[PAPER + list(OURS)]
groups = [("Histone marks (MCC)", list(m.index[:10])), ("Enhancers (MCC)", list(m.index[10:12])),
          ("Promoters (F1)", list(m.index[12:15])), ("Splice sites (accuracy / F1)", list(m.index[15:]))]


def nt_table(models, path, extra=None):
    """Bold = best of all nine models (within 0.0005), also where only some of them are shown."""
    n = len(models) + (extra is not None)
    lines, wins = [], {c: 0 for c in m.columns}
    for title, tasks in groups:
        lines.append(r"\multicolumn{" + str(n + 1) + r"}{l}{\emph{" + title + r"}} \\")
        for t in tasks:
            best = m.loc[t].max()
            bold = {c: abs(m.loc[t, c] - best) < 5e-4 for c in m.columns}
            for c in m.columns:
                wins[c] += bold[c]
            cells = [cell(m.loc[t, c], r.loc[t, c], bold[c]) for c in models]
            if extra is not None:
                p = m.loc[t, PAPER].max()
                who = "/".join(c for c in PAPER if abs(m.loc[t, c] - p) < 5e-4)
                v = f"{p:.3f}"
                cells = [(r"\textbf{" + v + "}" if abs(p - best) < 5e-4 else v) + r" {\scriptsize(" + who + ")}"] + cells
            lines.append(esc(t) + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    tot = [str(int(wins[c])) for c in models]
    if extra is not None:
        tot = [str(sum(abs(m.loc[t, PAPER].max() - m.loc[t].max()) < 5e-4 for t in m.index))] + tot
    lines.append("Tasks with the best mean & " + " & ".join(tot) + r" \\")
    names = ([extra] if extra is not None else []) + list(models)
    path.write_text("\n".join([r"\begin{tabular}{l" + "c" * n + "}", r"\toprule", "Task & " + " & ".join(names) + r" \\",
                               r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return wins


nt_table(list(OURS), TAB / "nt_ours.tex", extra="Best of Bio-xLSTM's five")
print("NT wins", nt_table(list(m.columns), TAB / "nt_all.tex"))

# Table: the difference between GBST-BERT and Transformer++ split into three one-factor steps
steps = [("Tokenizer", "GBST-T++ 1e-2", "Transformer++"), ("Pretraining LR", "GBST-T++ 2e-3", "GBST-T++ 1e-2"),
         ("Normalization", "GBST-BERT", "GBST-T++ 2e-3"), ("Total", "GBST-BERT", "Transformer++")]
short = {"Transformer++": "T++, 1e-2", "GBST-T++ 1e-2": "GBST-T++, 1e-2", "GBST-T++ 2e-3": "GBST-T++, 2e-3",
         "GBST-BERT": "GBST-BERT, 2e-3"}
import math
lines = []
for label, a, b in steps:
    d = m[a] - m[b]
    hi, lo = int((d > 5e-4).sum()), int((d < -5e-4).sum())
    k, n = min(hi, lo), hi + lo
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    if label == "Total":
        lines.append(r"\midrule")
    lines.append(" & ".join([label, short[b] + r" $\rightarrow$ " + short[a], f"{hi} / {18 - n} / {lo}", f"{p:.4f}" if p < .1 else f"{p:.2f}"]
                            + [f"${d[ts].mean():+.3f}$".replace("-0.000", "0.000").replace("+0.000", "0.000") for _, ts in groups]) + r" \\")
(TAB / "effects.tex").write_text("\n".join(
    [r"\begin{tabular}{llcccccc}", r"\toprule",
     r"& & Tasks & Sign & \multicolumn{4}{c}{Mean difference} \\", r"\cmidrule(lr){5-8}",
     r"Factor changed & From $\rightarrow$ to & up / tie / down & test $p$ & Histone & Enhancers & Promoters & Splice \\",
     r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
print((TAB / "effects.tex").read_text())

# Table: enhancer diagnosis
b = pd.read_csv(OUT / "kmer_baseline.csv", index_col=0)
lines = []
for t in b.index:
    ours = [f"{stat.loc[(t, run), (k, 'mean')]:.3f}" for run in OURS.values() for k in ("val", "test")]
    lines.append(" & ".join([esc(t)] + ours + [
        f"{b.loc[t, '4-mer MCC, validation']:.3f}", f"{b.loc[t, '4-mer MCC, test']:.3f}",
        f"{b.loc[t, '4-mer MCC, test without copies']:.3f}",
        f"{int(b.loc[t, 'test copies in train'])}/{int(b.loc[t, 'test sequences'])}"]) + r" \\")
head = ("".join(r"& \multicolumn{2}{c}{" + n + "} " for n in OURS) + r"& \multicolumn{3}{c}{4-mer logistic regression} & Test seqs. \\"
        "\n" + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-12}" + "\n"
        "Task " + "& val. & test " * 4 + r"& val. & test & no copies & in train \\")
(TAB / "enhancers.tex").write_text("\n".join([r"\begin{tabular}{l" + "c" * 12 + "}", r"\toprule", head, r"\midrule"] + lines
                                             + [r"\bottomrule", r"\end{tabular}"]) + "\n")
gap = (stat["val"]["mean"] - stat["test"]["mean"]).unstack()
print("largest gap outside enhancers:", gap.drop(["enhancers", "enhancers_types"]).max().max())

# Tables: the tasks (NT sizes and settings from the notebook's output)
import json
import re

nb = json.load(open(HERE.parent.parent / "notebooks" / "GBST_BERT_full_pipeline.ipynb"))
html = [ "".join(o["data"]["text/html"]) for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"]
         if "The 18 tasks" in "".join(o.get("data", {}).get("text/html", []))][0]
text = re.sub(r"\s+", " ", re.sub(r"<style.*?</style>|<[^>]+>", " ", html, flags=re.S))
rows = re.findall(r"(\S+) (histone mark|enhancer|promoter|splice site) (\d) (\d+) ([\d,]+) ([\d,]+) (MCC|F1|accuracy) (\S+) (\d+)", text)
assert len(rows) == 18
lines = [" & ".join([esc(r[0]), r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]]) + r" \\" for r in rows]
(TAB / "nt_tasks.tex").write_text("\n".join(
    [r"\begin{tabular}{llcrrrlcc}", r"\toprule",
     r"Task & Group & Classes & Length & Train & Test & Score & LR & Batch \\", r"\midrule"] + lines
    + [r"\bottomrule", r"\end{tabular}"]) + "\n")
