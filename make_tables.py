"""Tables and statistical analysis for the main study.

Reads   results/raw_results.csv
Writes  results/summary.csv   per dataset x method: mean, std, median
        results/stats.txt     Friedman, mean ranks, Nemenyi, Wilcoxon-Holm
        results/wins.txt      best / tied-best tallies
        results/derived.txt   further figures quoted in the manuscript
        tables/tab_*.tex      LaTeX tables used by the manuscript

Per-dataset summary statistic
-----------------------------
* Quality indices, WCSS and iteration count: mean over the 30 seeded runs
  for stochastic methods; the single value for deterministic methods.
* Runtimes (initialisation, Lloyd, total): median over the 30 seeded runs
  for stochastic methods; median over 5 repetitions for deterministic
  methods. The median is used for every method so that isolated
  scheduling delays do not enter the comparison.

Usage:  python make_tables.py
"""
import os

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
TABLES = os.path.join(HERE, "tables")
os.makedirs(TABLES, exist_ok=True)

METHODS = ["Random", "KMeans++", "KMeans||", "MaxMin", "FastGKM",
           "GKM++", "ECKM", "CCKM"]
HEAD = {"Random": "Random", "KMeans++": "KM++", "KMeans||": "KM$\\|$",
        "MaxMin": "MaxMin", "FastGKM": "FGKM", "GKM++": "GKM++",
        "ECKM": "ECKM", "CCKM": "CCKM", "CCKM-noQ": "CCKM-noQ"}
DS = ["Iris", "Seeds", "Ecoli", "Tetra", "Chainlink", "Flame", "Pathbased",
      "Aggregation", "R15", "D31", "Jain", "Compound", "Wine", "Glass",
      "Yeast", "Vehicle"]
QUALITY = ["SH", "DB", "CH", "ARI", "NMI", "AMI", "HM", "CM", "VM", "WCSS"]
HIGHER = {"SH", "CH", "ARI", "NMI", "AMI", "HM", "CM", "VM"}
TIME = {"init_t", "lloyd_t", "total_t"}
STOCH = {"Random", "KMeans++", "KMeans||", "GKM++"}
ALL_METRICS = QUALITY + ["IT", "init_t", "lloyd_t", "total_t"]

df = pd.read_csv(os.path.join(RESULTS, "raw_results.csv"))
agg = df.groupby(["dataset", "method"]).agg(
    {m: ["mean", "std", "median"] for m in ALL_METRICS})
agg.columns = ["_".join(c) for c in agg.columns]
agg = agg.reset_index()
agg.to_csv(os.path.join(RESULTS, "summary.csv"), index=False)


def stat(metric):
    """Per-dataset summary column used for a metric."""
    return f"{metric}_median" if metric in TIME else f"{metric}_mean"


def value(ds, m, metric):
    r = agg[(agg.dataset == ds) & (agg.method == m)]
    return np.nan if r.empty else r[stat(metric)].iloc[0]


def pivot(metric, methods=METHODS):
    """Datasets x methods matrix of the per-dataset statistic. Quality
    values are rounded to six decimals so that partitions that are equal
    up to floating-point noise are ranked as ties."""
    p = agg.pivot(index="dataset", columns="method",
                  values=stat(metric)).loc[DS, methods]
    return p if metric in TIME else p.round(6)


# ------------------------------------------------------------------ tables
def table(metric, caption, label, dec=4, scale=1.0, fname=None,
          show_std=True):
    lines = ["\\begin{table}[htbp]", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", "\\centering", "\\scriptsize",
             "\\setlength{\\tabcolsep}{2.5pt}",
             "\\begin{adjustbox}{max width=\\textwidth}",
             "\\begin{tabular}{@{}l" + "c" * len(METHODS) + "@{}}",
             "\\toprule",
             "Dataset & " + " & ".join(HEAD[m] for m in METHODS) + " \\\\",
             "\\midrule"]
    for ds in DS:
        cells, shown = [], {}
        for m in METHODS:
            v = value(ds, m, metric) * scale
            r = agg[(agg.dataset == ds) & (agg.method == m)]
            s = f"{v:.{dec}f}"
            if show_std and m in STOCH and metric not in TIME:
                sd = r[f"{metric}_std"].iloc[0] * scale
                s += f"{{\\scriptsize$\\pm${sd:.{dec}f}}}"
            cells.append(s)
            shown[m] = round(v, dec)
        best = (max if metric in HIGHER else min)(shown.values())
        cells = [f"\\textbf{{{s}}}" if shown[m] == best else s
                 for s, m in zip(cells, METHODS)]
        lines.append(ds + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
              "\\end{table}"]
    with open(os.path.join(TABLES, fname or f"tab_{metric}.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


common = ("mean{\\scriptsize$\\pm$std} over 30 seeded runs for the "
          "stochastic methods (Random, KM++, KM$\\|$, GKM++) and the single "
          "value for the deterministic methods (MaxMin, FGKM, ECKM, CCKM). "
          "Bold marks the best mean per dataset at the displayed precision "
          "and does not denote statistical significance")
table("ARI", f"Adjusted Rand Index (higher is better): {common}.", "tab:ari")
table("NMI", f"Normalised Mutual Information (higher is better): {common}.",
      "tab:nmi")
table("AMI", f"Adjusted Mutual Information (higher is better): {common}.",
      "tab:ami")
table("SH", f"Silhouette coefficient (higher is better): {common}.",
      "tab:sh")
table("DB", f"Davies--Bouldin index (lower is better): {common}.", "tab:db")
table("CH", f"Calinski--Harabasz index (higher is better): {common}.",
      "tab:ch", dec=1)
table("HM", f"Homogeneity (higher is better): {common}.", "tab:hm")
table("CM", f"Completeness (higher is better): {common}.", "tab:cm")
table("VM", f"V-measure (higher is better): {common}.", "tab:vm")
table("WCSS", "Final within-cluster sum of squares (lower is better): "
      f"{common}.", "tab:wcss", dec=1)
table("IT", "Lloyd iterations to convergence (lower is better): mean"
      "{\\scriptsize$\\pm$std} over 30 seeded runs for the stochastic "
      "methods and the single value for the deterministic methods. FGKM "
      "and GKM++ perform Lloyd refinements inside their initialisation, so "
      "their final count is close to one by construction; these two methods "
      "should be compared on total runtime.",
      "tab:it", dec=1)
time_note = ("median over 30 seeded runs for the stochastic methods and "
             "over five repetitions for the deterministic methods; single "
             "thread. Bold marks the lowest value per dataset at the "
             "displayed precision")
table("init_t", f"Initialisation time in milliseconds (lower is better): "
      f"{time_note}.", "tab:initt", dec=2, scale=1000.0, show_std=False)
table("total_t", "Total runtime in milliseconds, initialisation plus Lloyd "
      f"phase (lower is better): {time_note}.", "tab:totalt", dec=2,
      scale=1000.0, show_std=False)

# ablation table
lines = ["\\begin{table}[htbp]",
         "\\caption{Ablation study: CCKM (centroid of the densest quadrant "
         "of each annulus) against CCKM-noQ (centroid of the whole "
         "annulus). The better value per dataset is in bold.}",
         "\\label{tab:ablation}", "\\centering", "\\scriptsize",
         "\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
         " & \\multicolumn{2}{c}{ARI} & \\multicolumn{2}{c}{SH} & "
         "\\multicolumn{2}{c}{WCSS} & \\multicolumn{2}{c}{IT} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}"
         "\\cmidrule(lr){8-9}",
         "Dataset & noQ & CCKM & noQ & CCKM & noQ & CCKM & noQ & CCKM \\\\",
         "\\midrule"]
for ds in DS:
    row = [ds]
    for met, dec in [("ARI", 4), ("SH", 4), ("WCSS", 1), ("IT", 0)]:
        vals = {m: value(ds, m, met) for m in ["CCKM-noQ", "CCKM"]}
        rounded = {m: round(v, dec) for m, v in vals.items()}
        best = (max if met in HIGHER else min)(rounded.values())
        for m in ["CCKM-noQ", "CCKM"]:
            s = f"{vals[m]:.{dec}f}"
            row.append(f"\\textbf{{{s}}}" if rounded[m] == best else s)
    lines.append(" & ".join(row) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
with open(os.path.join(TABLES, "tab_ablation.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------- wins
def best_set(ds, metric):
    vals = {m: value(ds, m, metric) for m in METHODS}
    b = (max if metric in HIGHER else min)(vals.values())
    return {m for m, v in vals.items()
            if abs(v - b) < 1e-9 or round(v, 4) == round(b, 4)}


with open(os.path.join(RESULTS, "wins.txt"), "w") as f:
    tally = {m: 0 for m in METHODS}
    excl = {m: 0 for m in METHODS}
    for ds in DS:
        for met in QUALITY:
            b = best_set(ds, met)
            for m in b:
                tally[m] += 1
            if len(b) == 1:
                excl[next(iter(b))] += 1
    f.write(f"quality metric-dataset pairs: {len(DS) * len(QUALITY)}\n")
    for m in METHODS:
        f.write(f"  {m:10s} best-or-tied {tally[m]:3d}   "
                f"sole best {excl[m]:3d}\n")

# ------------------------------------------------------------- statistics
rep = []
ranks_all = {}
for metric in ["ARI", "NMI", "AMI", "SH", "DB", "CH", "WCSS", "IT",
               "init_t", "total_t"]:
    piv = pivot(metric)
    vals = piv.values
    ranks = (-piv if metric in HIGHER else piv).rank(axis=1)
    ranks_all[metric] = ranks.mean()
    chi2, p = sps.friedmanchisquare(*[vals[:, j]
                                      for j in range(vals.shape[1])])
    rep.append(f"\n=== {metric} (N={piv.shape[0]} datasets, "
               f"{len(METHODS)} methods; statistic: "
               f"{'median' if metric in TIME else 'mean'}) ===")
    rep.append(f"Friedman chi2={chi2:.3f}, p={p:.4g}")
    rep.append("Mean ranks: " + ", ".join(
        f"{m}={ranks[m].mean():.2f}" for m in METHODS))
    nem = sp.posthoc_nemenyi_friedman(vals)
    nem.index = nem.columns = METHODS
    rep.append("Nemenyi p vs CCKM: " + ", ".join(
        f"{m}={nem.loc['CCKM', m]:.4f}" for m in METHODS if m != "CCKM"))
    pvals, names, direction = [], [], {}
    for m in METHODS:
        if m == "CCKM":
            continue
        x, y = piv["CCKM"].values, piv[m].values
        if np.allclose(x, y):
            pw = 1.0
        else:
            try:
                pw = sps.wilcoxon(x, y).pvalue
            except ValueError:
                pw = 1.0
        better = (x > y) if metric in HIGHER else (x < y)
        worse = (x < y) if metric in HIGHER else (x > y)
        direction[m] = f"{int(better.sum())}W/{int(worse.sum())}L"
        pvals.append(pw)
        names.append(m)
    order = np.argsort(pvals)
    holm, running = {}, 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - i) * pvals[idx]))
        holm[names[idx]] = running
    rep.append("Wilcoxon signed-rank, Holm-adjusted p, CCKM vs "
               "(CCKM wins/losses over datasets): " + ", ".join(
                   f"{m}={holm[m]:.4f} [{direction[m]}]" for m in names))
with open(os.path.join(RESULTS, "stats.txt"), "w") as f:
    f.write("\n".join(rep) + "\n")

# ------------------------------------------------------- derived figures
out = []
w = pivot("WCSS", METHODS + ["CCKM-noQ"])
rel = w.div(w[METHODS].min(axis=1), axis=0) - 1.0
out.append("WCSS excess over the best of the eight methods (%), per "
           "dataset:")
out.append((100 * rel).round(2).to_string())
out.append("median excess (%): " + ", ".join(
    f"{m}={100 * rel[m].median():.2f}" for m in METHODS))
it = pivot("init_t")
out.append("\nInitialisation time ratio to CCKM, per dataset "
           "(min / median / max):")
for m in METHODS:
    r = it[m] / it["CCKM"]
    out.append(f"  {m:10s} {r.min():10.2f} {r.median():10.2f} "
               f"{r.max():10.2f}")
out.append("max CCKM init (ms): %.3f" % (1000 * it["CCKM"].max()))
tt = pivot("total_t")
out.append("\nTotal time: number of datasets on which CCKM is faster "
           "than each baseline:")
for m in METHODS[:-1]:
    out.append(f"  {m:10s} {(tt['CCKM'] < tt[m]).sum()} of {len(DS)}")
itn = pivot("IT")
out.append("\nIT: CCKM below Random mean on: " + ", ".join(
    d for d in DS if itn.loc[d, "CCKM"] < itn.loc[d, "Random"]))
out.append("IT: CCKM above Random mean on: " + ", ".join(
    d for d in DS if itn.loc[d, "CCKM"] > itn.loc[d, "Random"]))
a = pivot("ARI", ["CCKM-noQ", "CCKM"])
dlt = a["CCKM"] - a["CCKM-noQ"]
out.append("\nAblation ARI (CCKM minus noQ): higher on "
           + ", ".join(d for d in DS if dlt[d] > 5e-5)
           + " | equal (4 d.p.) on "
           + ", ".join(d for d in DS if abs(dlt[d]) <= 5e-5)
           + " | lower on " + ", ".join(d for d in DS if dlt[d] < -5e-5))
out.append("Ablation ARI difference by dataset: "
           + ", ".join(f"{d}={dlt[d]:+.5f}" for d in DS))
nf = df[df.method.isin(["CCKM", "CCKM-noQ"])].pivot(
    index="dataset", columns="method", values="n_clusters_found").loc[DS]
out.append("\nNon-empty clusters in the final partition (k requested):")
out.append(nf.to_string())
with open(os.path.join(RESULTS, "derived.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
print("tables ->", TABLES, "| statistics ->", RESULTS)


# ------------------------------------------------- scalability experiment
def fmt_time(v):
    if np.isnan(v):
        return "--"
    if v < 0.001:
        return f"{v * 1000:.2f}\\,ms"
    if v < 0.01:
        return f"{v * 1000:.1f}\\,ms"
    if v < 1:
        return f"{v * 1000:.0f}\\,ms"
    return f"{v:.2f}\\,s"


scal_path = os.path.join(RESULTS, "scalability_results.csv")
if os.path.exists(scal_path):
    sc = pd.read_csv(scal_path)
    med = sc.groupby(["n", "k", "method"]).agg(
        init_t=("init_t", "median"), total_t=("total_t", "median"),
        IT=("IT", "mean")).reset_index()
    med.to_csv(os.path.join(RESULTS, "scalability_summary.csv"),
               index=False)
    order = ["Random", "KMeans++", "KMeans||", "MaxMin", "ECKM", "FastGKM",
             "GKM++", "CCKM"]
    for col, label, what in [
            ("init_t", "tab:scalability", "initialisation time"),
            ("total_t", "tab:scalabilitytotal",
             "total runtime (initialisation plus Lloyd phase)")]:
        lines = ["\\begin{table}[htbp]",
                 "\\caption{Scalability experiment on synthetic Gaussian "
                 f"blobs ($d=10$, standardised): median {what}. Stochastic "
                 "methods: five seeds; deterministic methods: "
                 + ("median of three repetitions of the initialisation"
                    if col == "init_t" else
                    "median initialisation time plus one Lloyd run")
                 + ". A dash marks a method that was not run at that "
                 "size.}",
                 f"\\label{{{label}}}", "\\centering", "\\scriptsize",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{adjustbox}{max width=\\textwidth}",
                 "\\begin{tabular}{@{}rr" + "c" * len(order) + "@{}}",
                 "\\toprule",
                 "$n$ & $k$ & " + " & ".join(HEAD[m] for m in order)
                 + " \\\\", "\\midrule"]
        sizes = sorted(med.n.unique())
        for n in sizes:
            for k in sorted(med.k.unique()):
                cells = []
                for m in order:
                    r = med[(med.n == n) & (med.k == k) & (med.method == m)]
                    cells.append(fmt_time(r[col].iloc[0]) if len(r)
                                 else "--")
                lines.append(f"$10^{{{int(round(np.log10(n)))}}}$ & {k} & "
                             + " & ".join(cells) + " \\\\")
            if n != sizes[-1]:
                lines.append("\\midrule")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
                  "\\end{table}"]
        name = ("tab_scalability.tex" if col == "init_t"
                else "tab_scalability_total.tex")
        with open(os.path.join(TABLES, name), "w") as f:
            f.write("\n".join(lines) + "\n")

ks_path = os.path.join(RESULTS, "ksweep_results.csv")
if os.path.exists(ks_path):
    ks = pd.read_csv(ks_path)
    order = ["KMeans++", "MaxMin", "CCKM"]
    lines = ["\\begin{table}[htbp]",
             "\\caption{Initialisation time against the number of clusters "
             "$k$ at fixed size ($n = 2\\times10^{5}$, $d = 10$, synthetic "
             "Gaussian blobs): median of five repetitions, in "
             "milliseconds.}", "\\label{tab:ksweep}", "\\centering",
             "\\small", "\\begin{tabular}{@{}rccc@{}}", "\\toprule",
             "$k$ & " + " & ".join(HEAD[m] for m in order) + " \\\\",
             "\\midrule"]
    for k in sorted(ks.k.unique()):
        cells = [f"{1000 * ks[(ks.k == k) & (ks.method == m)].init_t_median.iloc[0]:.1f}"
                 for m in order]
        lines.append(f"{k} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(TABLES, "tab_ksweep.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
print("scalability tables written")


# ---------------------------------- supplementary comparison: ANTENNA-S
ant_path = os.path.join(RESULTS, "antenna_results.csv")
if os.path.exists(ant_path):
    ant = pd.read_csv(ant_path).set_index("dataset")
    ok = [d for d in DS if ant.loc[d, "status"] == "ok"]
    lines = ["\\begin{table}[htbp]",
             "\\caption{Comparison of CCKM with the seeding step of ANTENNA "
             "applied to all features (ANTENNA-S). Both methods are "
             "deterministic. Initialisation times are medians of five "
             "repetitions, in milliseconds. A dash marks the dataset on "
             "which the ANTENNA procedure yields no seeds. The better value "
             "per dataset is in bold.}",
             "\\label{tab:antenna}", "\\centering", "\\scriptsize",
             "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{adjustbox}{max width=\\textwidth}",
             "\\begin{tabular}{@{}lcccccccccc@{}}", "\\toprule",
             " & \\multicolumn{2}{c}{ARI} & \\multicolumn{2}{c}{SH} & "
             "\\multicolumn{2}{c}{WCSS} & \\multicolumn{2}{c}{IT} & "
             "\\multicolumn{2}{c}{Init.\\ time} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}"
             "\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
             "Dataset & ANT-S & CCKM & ANT-S & CCKM & ANT-S & CCKM & ANT-S "
             "& CCKM & ANT-S & CCKM \\\\", "\\midrule"]
    for ds in DS:
        row = [ds]
        for met, dec, scale in [("ARI", 4, 1), ("SH", 4, 1), ("WCSS", 1, 1),
                                ("IT", 0, 1), ("init_t", 2, 1000.0)]:
            c = value(ds, "CCKM", met) * scale
            if ds not in ok:
                row += ["--", f"{c:.{dec}f}"]
                continue
            a = ant.loc[ds, met] * scale
            ra, rc = round(a, dec), round(c, dec)
            best = (max if met in HIGHER else min)(ra, rc)
            row += [f"\\textbf{{{v:.{dec}f}}}" if r == best
                    else f"{v:.{dec}f}" for v, r in [(a, ra), (c, rc)]]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
              "\\end{table}"]
    with open(os.path.join(TABLES, "tab_antenna.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    rep = [f"ANTENNA-S yields seeds on {len(ok)} of {len(DS)} datasets; "
           "none on: " + ", ".join(d for d in DS if d not in ok),
           "distinct seeds / k: " + ", ".join(
               f"{d}={int(ant.loc[d, 'distinct_seeds'])}" for d in ok),
           "", "CCKM against ANTENNA-S on these datasets (Wilcoxon "
           "signed-rank, two-sided, unadjusted):"]
    for met in ["ARI", "NMI", "AMI", "SH", "DB", "WCSS", "IT", "init_t",
                "total_t"]:
        c = np.array([value(d, "CCKM", met) for d in ok])
        a = ant.loc[ok, met].values.astype(float)
        if met not in TIME:
            c, a = c.round(6), a.round(6)
        better = (c > a) if met in HIGHER else (c < a)
        worse = (c < a) if met in HIGHER else (c > a)
        p = sps.wilcoxon(c, a).pvalue if not np.allclose(c, a) else 1.0
        rep.append(f"  {met:8s} CCKM better {int(better.sum()):2d}, worse "
                   f"{int(worse.sum()):2d}, equal "
                   f"{len(ok) - int(better.sum()) - int(worse.sum()):2d}; "
                   f"p = {p:.4f}")
    rep.append("")
    rep.append("Nine methods on these datasets (Friedman; mean ranks):")
    nine = METHODS + ["ANTENNA-S"]
    for met in ["ARI", "NMI", "SH", "DB", "WCSS", "IT", "init_t", "total_t"]:
        piv = pivot(met).loc[ok].copy()
        col = ant.loc[ok, met].astype(float)
        piv["ANTENNA-S"] = col if met in TIME else col.round(6)
        ranks = (-piv if met in HIGHER else piv).rank(axis=1)
        chi2, p = sps.friedmanchisquare(*[piv[m].values for m in nine])
        rep.append(f"  {met:8s} chi2={chi2:.2f}, p={p:.4g}; " + ", ".join(
            f"{m}={ranks[m].mean():.2f}" for m in nine))
    ratio = ant.loc[ok, "init_t"].astype(float) / np.array(
        [value(d, "CCKM", "init_t") for d in ok])
    rep.append(f"\ninit time ratio ANTENNA-S / CCKM: min {ratio.min():.1f}, "
               f"median {ratio.median():.1f}, max {ratio.max():.1f}")
    with open(os.path.join(RESULTS, "stats_antenna.txt"), "w") as f:
        f.write("\n".join(rep) + "\n")
    print("ANTENNA-S comparison written")


# ------------------------- final WCSS in the scalability experiment
if os.path.exists(scal_path):
    w = sc.groupby(["n", "k", "method"]).WCSS.mean().unstack()
    rel = w.div(w.min(axis=1), axis=0)
    rel.round(4).to_csv(os.path.join(RESULTS, "scalability_wcss_ratio.csv"))
    order = ["Random", "KMeans++", "KMeans||", "MaxMin", "ECKM", "FastGKM",
             "GKM++", "CCKM-noQ", "CCKM"]
    lines = ["\\begin{table}[htbp]",
             "\\caption{Scalability experiment: final WCSS divided by the "
             "lowest WCSS among the methods run at that size (mean over the "
             "seeds for the stochastic methods). A value of 1.00 marks the "
             "best method. A dash marks a method that was not run.}",
             "\\label{tab:scalabilitywcss}", "\\centering", "\\scriptsize",
             "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{adjustbox}{max width=\\textwidth}",
             "\\begin{tabular}{@{}rr" + "c" * len(order) + "@{}}",
             "\\toprule",
             "$n$ & $k$ & " + " & ".join(HEAD[m] for m in order) + " \\\\",
             "\\midrule"]
    sizes = sorted(sc.n.unique())
    for n in sizes:
        for k in sorted(sc.k.unique()):
            cells = ["--" if np.isnan(rel.loc[(n, k), m])
                     else f"{rel.loc[(n, k), m]:.2f}" for m in order]
            lines.append(f"$10^{{{int(round(np.log10(n)))}}}$ & {k} & "
                         + " & ".join(cells) + " \\\\")
        if n != sizes[-1]:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
              "\\end{table}"]
    with open(os.path.join(TABLES, "tab_scalability_wcss.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("scalability WCSS table written")


# ------------------- outcome of the complete ANTENNA procedure (suppl.)
full_path = os.path.join(RESULTS, "antenna_full_procedure.csv")
if os.path.exists(full_path):
    fp = pd.read_csv(full_path).set_index("dataset")
    word = {"no feature retained": "no feature retained",
            "no seeds": "fewer than $k$ patterns", "ok": "seeds obtained"}
    lines = ["\\begin{table}[htbp]",
             "\\caption{Outcome of the complete ANTENNA procedure, with its "
             "feature-selection step (threshold $0.5$ on the "
             "Davies--Bouldin index of each feature), on the sixteen "
             "datasets. The ARI is that of the partition obtained on the "
             "retained features.}",
             "\\label{tab:antennafull}", "\\centering", "\\small",
             "\\begin{tabular}{@{}lrrlc@{}}", "\\toprule",
             "Dataset & Features & Retained & Outcome & ARI \\\\",
             "\\midrule"]
    for ds in DS:
        r = fp.loc[ds]
        ari = f"{r['ARI']:.4f}" if r["status"] == "ok" else "--"
        lines.append(f"{ds} & {int(r['features'])} & {int(r['retained'])} "
                     f"& {word[r['status']]} & {ari} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(TABLES, "tab_antenna_full.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("ANTENNA full-procedure table written")
