"""Figures that replace the result tables of the manuscript (second revision, Reviewer 2, item 5).

Run from revision_jstars/:  python scripts/23_figures_revision2.py
All values are read from the CSV files and logs in results/ (written by scripts 13-17),
except the Pipeline 1 results (R/caret, 2023), which are not part of this package and are
transcribed from the manuscript. Every value plotted is printed, so the figures can be
checked against the tables in the Supplementary Material.
"""
import re, unicodedata, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import norm

R = "results/"; F = R + "figs/"; L = R + "logs/"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.fontsize": 6.5,
                     "pdf.fonttype": 42})
W1, W2 = 3.45, 7.16          # IEEE single- and double-column widths (in)
C = {"Point labels": "#4C72B0", "Filter": "#DD8452", "Relabel": "#55A868", "Relabel2": "#8172B3", "Manual labels": "#C44E52"}
log = lambda f: open(L + f, encoding="utf-8").read()
from decimal import Decimal, ROUND_HALF_UP
r2 = lambda v: str(Decimal(str(v)).quantize(Decimal("0.01"), ROUND_HALF_UP))  # 0.735 -> 0.74, as in the text
show = lambda name, obj: print(f"\n=== {name} ===\n{obj}")


def save(fig, name):
    fig.savefig(F + name, bbox_inches="tight", pad_inches=0.02); plt.close(fig); print("saved", F + name)


def dots(ax, y, x, lo=None, hi=None, color="k", marker="o", label=None, ms=3.6):
    x = np.asarray(x, float)
    if lo is not None:
        ax.errorbar(x, y, xerr=[x - np.asarray(lo, float), np.asarray(hi, float) - x], fmt="none", ecolor=color, elinewidth=0.8, capsize=1.6)
    ax.plot(x, y, marker, color=color, ms=ms, label=label, zorder=3, ls="none")


# ------------------------------------------------------------------ 1. class hierarchy + MapBiomas codes
def fig_hierarchy():
    L1 = [("Forest", [("Forest", "3, 5, 6, 49")]),
          ("Eucalyptus", [("Eucalyptus", "9")]),
          ("Grassland Veg.", [("Grassland", "12 (+ Cerrado, 4)"), ("Pasture", "15"), ("Bare Soil", "25"), ("Agriculture", "21, 39, 41, 46, 48")]),
          ("Rock Outcrop", [("Rock Outcrop", "29")]),
          ("Mining", [("Mining", "30")]),
          ("Urban Area", [("Urban Area", "24")]),
          ("Rivers & Lakes", [("Rivers & Lakes", "31, 33")])]
    rows = sum(len(s) for _, s in L1); fig, ax = plt.subplots(figsize=(W1, 2.9)); ax.set_axis_off()
    ax.set_xlim(0, 10); ax.set_ylim(-0.6, rows + 0.4)
    box = lambda x, y, w, t, fc: (ax.add_patch(FancyBboxPatch((x, y - 0.34), w, 0.68, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#555", lw=0.5)),
                                  ax.text(x + w / 2, y, t, ha="center", va="center", fontsize=6.8))
    ax.text(1.55, rows - 0.05, "Level 1", ha="center", fontsize=7, weight="bold"); ax.text(5.05, rows - 0.05, "Level 2 (final)", ha="center", fontsize=7, weight="bold")
    ax.text(8.45, rows - 0.05, "MapBiomas codes", ha="center", fontsize=7, weight="bold")
    y = rows - 1
    for l1, subs in L1:
        ys = [y - i for i in range(len(subs))]; ym = np.mean(ys)
        box(0.2, ym, 2.7, l1, "#DCE6F2")
        for (l2, codes), yy in zip(subs, ys):
            ax.plot([2.9, 3.4], [ym, yy], c="#777", lw=0.5) if len(subs) > 1 else ax.plot([2.9, 3.4], [yy, yy], c="#777", lw=0.5)
            box(3.4, yy, 3.3, l2, "#F2F2F2"); ax.text(6.95, yy, codes, va="center", fontsize=6.6)
        y -= len(subs)
    save(fig, "fig_r2_hierarchy.pdf")


# ------------------------------------------------------------------ 2. Pipeline 1 (transcribed: R/caret results, 2023)
def fig_pipeline1():
    P1 = pd.DataFrame({"model": ["Random Forest", "SVM", "Decision Tree", "AdaBag", "KNN", "MLP"],
                       "Balanced acc.": [0.959, 0.957, 0.956, 0.950, 0.940, 0.736],
                       "Macro-F1": [0.929, 0.926, 0.925, 0.914, 0.895, 0.554],
                       "Kappa": [0.917, 0.913, 0.912, 0.900, 0.879, 0.470]})
    show("Pipeline 1", P1)
    fig, ax = plt.subplots(figsize=(W1, 1.9)); y = np.arange(len(P1))[::-1]
    for (m, mk, c) in [("Balanced acc.", "o", "#4C72B0"), ("Macro-F1", "s", "#DD8452"), ("Kappa", "^", "#55A868")]:
        dots(ax, y, P1[m], color=c, marker=mk, label=m)
    for yy, v in zip(y, P1["Macro-F1"]): ax.text(1.005, yy, f"{v:.3f}", va="center", fontsize=6.3, transform=ax.get_yaxis_transform(), color="#DD8452")
    ax.set_yticks(y); ax.set_yticklabels(P1.model); ax.set_xlim(0.4, 1.0); ax.set_xlabel("Score (mean over 100 hold-out runs)")
    ax.grid(axis="x", lw=0.3, alpha=0.5); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    save(fig, "fig_r2_pipeline1.pdf")


# ------------------------------------------------------------------ 3. threshold curve (adds training-set size)
def fig_threshold():
    t = pd.read_csv(R + "tables/threshold300.csv"); show("threshold", t.round(3))
    fig, ax = plt.subplots(figsize=(W1, 2.9)); x = np.arange(len(t))
    for col, lab, m, c in [("man", "Independent manual test (7 classes; threshold-sweep design)", "o", "#2C7FB8"),
                           ("dom", "Full test, dominant-class reference", "s", "#41AB5D"), ("pt", "Full test, point-label reference", "^", "#E6550D")]:
        ax.plot(x, t[col], marker=m, ms=3.5, lw=1.1, label=lab, c=c)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}\n{n/1000:.1f}k" for v, n in zip(t.tau, t.n_train)])
    for xx, v in zip(x, t.man): ax.text(xx, v + 0.012, f"{v:.3f}", ha="center", fontsize=5.6, color="#2C7FB8")
    ax.set_xlabel(r"Training purity threshold $\tau$ (0 = no filtering) / training polygons"); ax.set_ylabel("Macro-F1"); ax.set_ylim(0.3, 0.92)
    ax.grid(axis="y", lw=0.3, alpha=0.5); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30))
    save(fig, "fig02_threshold_curve_rev.pdf")


# ------------------------------------------------------------------ 4. macro-F1 by purity range of the test objects
def fig_purity_range():
    s = log("14_threshold_and_strategy_analysis.txt"); out = {}
    for tau in ["0.0", "0.6"]:
        line = re.search(rf"^{tau} (\{{.*\}}) \| completo ([\d.]+) \| só P>=0.6 ([\d.]+)", s, re.M)
        d = eval(line.group(1)); out[tau] = [d[k][1] for k in d] + [float(line.group(2)), float(line.group(3))]; n = [d[k][0] for k in d]
    labs = [r"$<0.4$", r"$0.4$–$0.6$", r"$0.6$–$0.8$", r"$\geq 0.8$", "All", r"$\geq 0.6$ only"]
    df = pd.DataFrame({"range": labs, "n": n + [16564, 6206], "No filter": out["0.0"], "tau=0.6": out["0.6"]}); show("purity range", df)
    fig, ax = plt.subplots(figsize=(W1, 2.2)); x = np.arange(6).astype(float); x[4:] += 0.6; w = 0.38
    for k, (col, c, lab) in enumerate([("No filter", C["Point labels"], "Trained without filtering"), ("tau=0.6", C["Filter"], r"Trained with $\tau=0.6$")]):
        b = ax.bar(x + (k - 0.5) * w, df[col], w, color=c, label=lab)
        for xx, v in zip(x + (k - 0.5) * w, df[col]): ax.text(xx, v + 0.01, r2(v), ha="center", fontsize=5.6)
    ax.axvline(4.05, c="#999", lw=0.5, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n{v:,}" for l, v in zip(labs, df.n)], fontsize=6.0); ax.set_xlabel("Test objects (number of polygons)", fontsize=6.6)
    ax.text(1.5, 0.93, r"Test objects by $P_{\mathrm{label}}$ range", ha="center", fontsize=6.6); ax.text(5.1, 0.93, "Pooled", ha="center", fontsize=6.6)
    ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1 (vs point label)"); ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig_r2_purity_range.pdf")


def perclass(file, order, strategies, colors, markers, fname, xlab, h, xlim):
    t = pd.read_csv(R + "tables/" + file); t = t[t.strategy.isin(strategies)]
    show(fname, t.pivot(index="class", columns="strategy", values="f1").round(2).loc[order, strategies])
    fig, ax = plt.subplots(figsize=(W1, h)); y0 = np.arange(len(order))[::-1]; off = np.linspace(-0.27, 0.27, len(strategies))
    for k, s in enumerate(strategies):
        g = t[t.strategy == s].set_index("class").loc[order]
        dots(ax, y0 + off[::-1][k], g.f1, g.f1_lo, g.f1_hi, colors[k], markers[k], label=strategies[k], ms=3)
    ax.set_yticks(y0); ax.set_yticklabels([f"{c} ({int(t[t['class'] == c].support.iloc[0]):,})" for c in order])
    for yy in y0[:-1]: ax.axhline(yy - 0.5, c="#ddd", lw=0.4)
    ax.set_xlim(*xlim); ax.set_xlabel(xlab); ax.grid(axis="x", lw=0.3, alpha=0.5)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0), handletextpad=0.2, columnspacing=0.8)
    save(fig, fname)


# ------------------------------------------------------------------ 5. class-wise F1 on the full common test set
def fig_perclass_full():
    order = ["Forest", "Eucalyptus", "Pasture", "Grassland", "Agriculture", "Bare Soil", "Mining", "Urban Area", "Rock Outcrop", "Rivers & Lakes"]
    perclass("tableS_perclass_fulltest.csv", order, ["Point labels", "Filter 0.6", "Dominant relabel"],
             [C["Point labels"], C["Filter"], C["Relabel"]], ["o", "s", "D"], "fig_r2_perclass_full.pdf",
             "F1 vs point label (full common test set), 95% CI", 3.0, (0, 0.8))


# ------------------------------------------------------------------ 6. comparison of label strategies (threshold-sweep design)
def fig_strategies():
    s = log("14_threshold_and_strategy_analysis.txt"); names = {"Point": "Point labels", "Filter": r"Purity filter ($\tau=0.6$)", "Relabel": "Dominant-class relabeling", "Relabel+drop": r"Relabeling, $P_{\mathrm{dominant}}\geq0.5$"}
    rows = []
    for k in names:
        m = re.search(rf"^{re.escape(k)}\s+ntrain (\d+) pt ([\d.]+) dom ([\d.]+) manual ([\d.]+)", s, re.M)
        a10 = re.search(rf"^ok10 {re.escape(k)}\s+([\d.]+)% \[([\d.]+), ([\d.]+)\]", s, re.M); a7 = re.search(rf"^ok7 {re.escape(k)}\s+([\d.]+)% \[([\d.]+), ([\d.]+)\]", s, re.M)
        rows.append(dict(strategy=names[k], n_train=int(m[1]), pt=float(m[2]), dom=float(m[3]), man=float(m[4]),
                         a10=float(a10[1]), a10lo=float(a10[2]), a10hi=float(a10[3]), a7=float(a7[1]), a7lo=float(a7[2]), a7hi=float(a7[3])))
    d = pd.DataFrame(rows); show("strategies", d); col = [C["Point labels"], C["Filter"], C["Relabel"], C["Relabel2"]]
    short = ["Point labels", r"Filter ($\tau=0.6$)", "Relabeling", r"Relabel., $P_{\mathrm{dom}}\geq0.5$"]
    share = [f"{100 * n / d.n_train[0]:.0f}%" for n in d.n_train]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9), sharey=True, gridspec_kw={"width_ratios": [1.2, 0.8, 1.1], "wspace": 0.18})
    y = np.arange(len(d))[::-1]
    for i in range(len(d)):
        axs[0].plot([d.pt[i], d.dom[i]], [y[i]] * 2, c="#ccc", lw=0.8, zorder=1)
        dots(axs[0], [y[i]], [d.pt[i]], color=col[i], marker="o"); dots(axs[0], [y[i]], [d.dom[i]], color=col[i], marker="s")
        axs[0].text(d.pt[i] - 0.01, y[i], f"{d.pt[i]:.3f}", fontsize=5.6, ha="right", va="center"); axs[0].text(d.dom[i] + 0.01, y[i], f"{d.dom[i]:.3f}", fontsize=5.6, va="center")
        dots(axs[1], [y[i]], [d.man[i]], color=col[i], marker="o"); axs[1].text(d.man[i] + 0.003, y[i], f"{d.man[i]:.3f}", fontsize=5.6, va="center")
        dots(axs[2], [y[i] + 0.14], [d.a10[i]], [d.a10lo[i]], [d.a10hi[i]], col[i], "o"); dots(axs[2], [y[i] - 0.14], [d.a7[i]], [d.a7lo[i]], [d.a7hi[i]], col[i], "^")
    axs[0].set_yticks(y); axs[0].set_yticklabels([f"{a} ({sh})" for a, sh in zip(short, share)]); axs[0].set_ylim(-0.6, 3.6)
    axs[0].set_xlim(0.30, 0.70); axs[0].set_xlabel("(a) Macro-F1, full common test set")
    axs[0].plot([], [], "o", c="#555", ms=3.4, label="vs point label"); axs[0].plot([], [], "s", c="#555", ms=3.4, label="vs dominant class")
    axs[0].legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.1)
    axs[1].set_xlim(0.81, 0.885); axs[1].set_xlabel("(b) Macro-F1, manual test set"); axs[1].locator_params(axis="x", nbins=4)
    axs[1].text(0.5, 1.05, "threshold-sweep design", transform=axs[1].transAxes, ha="center", fontsize=6.4, style="italic")
    axs[2].set_xlim(35, 86); axs[2].set_xlabel("(c) Agreement with the audit (%)")
    axs[2].plot([], [], "o", c="#555", ms=3.4, label="10 classes"); axs[2].plot([], [], "^", c="#555", ms=3.4, label="7 macro-classes")
    axs[2].legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.1)
    for ax in axs: ax.grid(axis="x", lw=0.3, alpha=0.5)
    save(fig, "fig_r2_strategies.pdf")


# ------------------------------------------------------------------ 7. independent manual test set, controlled comparison
def fig_manual():
    t = pd.read_csv(R + "tables/tableS_perclass_manualtest.csv"); s = log("07_manual_test_analysis.txt")
    var = {"R_bruto": "Point labels", "F_pureza0.6": "Filter 0.6", "D_relabel_dom": "Dominant relabel", "DF_relabel_dom_filtro0.6": "Relabel + filter", "M_manual": "Manual labels"}
    mac = {var[k]: [float(v) for v in re.search(rf"^{re.escape(k)}\s+F1 ([\d.]+) \[([\d.]+),([\d.]+)\]", s, re.M).groups()] for k in var}
    show("manual macro-F1 (controlled design)", mac)
    order = ["Forest", "Eucalyptus", "Grassland Veg.", "Mining", "Urban Area", "Rock Outcrop", "Rivers & Lakes"]; strat = list(var.values())
    lab = {"Point labels": "Point labels", "Filter 0.6": r"Filter ($\tau=0.6$)", "Dominant relabel": "Relabeling", "Relabel + filter": r"Relabel. + filter$^{*}$", "Manual labels": "Manual labels"}
    col = [C["Point labels"], C["Filter"], C["Relabel"], C["Relabel2"], C["Manual labels"]]; mk = ["o", "s", "D", "v", "*"]
    show("manual per-class", t.pivot(index="class", columns="strategy", values="f1").round(2).loc[order, strat])
    fig, ax = plt.subplots(figsize=(W2, 2.1)); x0 = np.arange(len(order) + 1).astype(float); x0[-1] += 0.4; off = np.linspace(-0.3, 0.3, 5)
    for k, st in enumerate(strat):
        g = t[t.strategy == st].set_index("class").loc[order]
        f, lo, hi = list(g.f1) + [mac[st][0]], list(g.f1_lo) + [mac[st][1]], list(g.f1_hi) + [mac[st][2]]
        f, lo, hi = map(np.array, (f, lo, hi))
        ax.errorbar(x0 + off[k], f, yerr=[f - lo, hi - f], fmt="none", ecolor=col[k], elinewidth=0.8, capsize=1.4)
        ax.plot(x0 + off[k], f, mk[k], color=col[k], ms=4.2 if mk[k] == "*" else 3.2, label=lab[st], ls="none", zorder=3)
    ax.axvline(x0[-1] - 0.7, c="#999", lw=0.5, ls=":")
    sup = t.groupby("class").support.first()
    ax.set_xticks(x0); brk = {"Grassland Veg.": "Grassland\nVeg.", "Rock Outcrop": "Rock\nOutcrop", "Rivers & Lakes": "Rivers &\nLakes", "Urban Area": "Urban\nArea"}
    ax.set_xticklabels([f"{brk.get(c, c)}\n({sup[c]})" for c in order] + ["Macro-F1\n(1,395)"], fontsize=6.6); ax.set_ylabel("F1 (95% CI)")
    ax.set_ylim(0.6, 1.0); ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.2)
    save(fig, "fig_r2_manual_test.pdf")


# ------------------------------------------------------------------ 8. blind audit: agreement by purity range + causes of disagreement
def wilson(k, n, z=norm.ppf(0.975)):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h


def fig_audit():
    a = pd.read_csv(R + "audit/auditoria_resultado_completo.csv"); a = a[a.vis != "indeterminado"]
    nm = lambda s: unicodedata.normalize("NFKD", str(s).strip().lower()).encode("ascii", "ignore").decode()
    a = a.assign(ok_p=a.ass.map(nm) == a.vis.map(nm), ok_d=a.dom.map(nm) == a.vis.map(nm))
    rows = []
    for fx, lab in [("baixa", r"$<0.4$"), ("media", r"$0.4$–$0.6$"), ("alta", r"$\geq0.6$")]:
        g = a[a.faixa3 == fx]
        for c, ref in [("ok_p", "Point label"), ("ok_d", "Dominant class")]:
            lo, hi = wilson(g[c].sum(), len(g)); rows.append(dict(range=lab, ref=ref, n=len(g), agree=100 * g[c].mean(), lo=100 * lo, hi=100 * hi))
    A = pd.DataFrame(rows); show("audit agreement (unweighted, Wilson)", A.round(1))
    dv = pd.read_csv(R + "audit/auditoria_divergencias.csv")
    cause = {"ponto": "Point not representative\n(dominant class matches)", "MapBiomas e ponto": "MapBiomas and point agree,\ninterpreter differs",
             "nenhum": "No MapBiomas label\nmatches", "mudan": "Recent land-cover change\n(2021–2023)"}
    dv["c"] = dv.causa.map(lambda s: next(v for k, v in cause.items() if s.startswith(k)))
    ct = pd.crosstab(dv.c, dv.faixa3).reindex(index=list(cause.values()), columns=["baixa", "media", "alta"]).fillna(0).astype(int); show("audit causes", ct)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 1.85), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.55})
    x = np.arange(3); w = 0.36
    for k, (ref, c) in enumerate([("Point label", C["Point labels"]), ("Dominant class", C["Relabel"])]):
        g = A[A.ref == ref]; xx = x + (k - 0.5) * w
        axs[0].bar(xx, g.agree, w, color=c, label=ref, yerr=[g.agree - g.lo, g.hi - g.agree], error_kw=dict(elinewidth=0.7, capsize=1.6))
        for xi, v in zip(xx, g.agree): axs[0].text(xi, 3, f"{v:.1f}", ha="center", fontsize=5.6, color="white")
    n = A.groupby("range", sort=False).n.first()
    axs[0].set_xticks(x); axs[0].set_xticklabels([f"{r}\n$n$={v}" for r, v in n.items()]); axs[0].set_xlabel(r"$P_{\mathrm{label}}$ range")
    axs[0].set_ylabel("Agreement with interpreter (%)"); axs[0].set_ylim(0, 100); axs[0].legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axs[0].set_title("(a) Agreement of the labels (unweighted)", fontsize=7, y=1.13)
    cc = ["#4C72B0", "#DD8452", "#937860", "#8C8C8C"]; left = np.zeros(3); yy = np.arange(3)[::-1]
    for (cname, row), c in zip(ct.iterrows(), cc):
        axs[1].barh(yy, row.values, left=left, color=c, label=cname, height=0.6)
        for yi, l, v in zip(yy, left, row.values):
            if v >= 4: axs[1].text(l + v / 2, yi, str(v), ha="center", va="center", fontsize=5.8, color="white")
        left += row.values
    for yi, v in zip(yy, left): axs[1].text(v + 1, yi, f"{int(v)}", va="center", fontsize=6)
    axs[1].set_yticks(yy); axs[1].set_yticklabels([r"$<0.4$", r"$0.4$–$0.6$", r"$\geq0.6$"]); axs[1].set_ylabel(r"$P_{\mathrm{label}}$ range")
    axs[1].set_xlabel("Disagreements with the point label (159)"); axs[1].set_xlim(0, 90)
    axs[1].legend(frameon=False, fontsize=5.7, loc="center left", bbox_to_anchor=(1.0, 0.5), labelspacing=0.9)
    axs[1].set_title("(b) Causes of disagreement", fontsize=7, y=1.13)
    save(fig, "fig_r2_audit.pdf")


# ------------------------------------------------------------------ 9. model comparison + pairwise differences, 10. ablation
def parse_pooled():
    s = log("16_model_comparison_stats.txt"); d = {}
    for m in re.finditer(r"^(\w+)\s+f1_macro ([\d.]+) \[([\d.]+),([\d.]+)\]\s+bal_acc ([\d.]+) \[([\d.]+),([\d.]+)\]\s+acc ([\d.]+) \[([\d.]+),([\d.]+)\]\s+kappa ([\d.]+) \[([\d.]+),([\d.]+)\]", s, re.M):
        v = list(map(float, m.groups()[1:])); d[m[1]] = {k: v[3 * i:3 * i + 3] for i, k in enumerate(["f1_macro", "bal_acc", "acc", "kappa"])}
    return s, d


def fig_models():
    s, d = parse_pooled(); M = ["RF_flat", "XGB_flat", "XGB_hier"]; lab = {"RF_flat": "RF flat", "XGB_flat": "XGB flat", "XGB_hier": "XGB hier."}
    met = [("f1_macro", "Macro-F1"), ("bal_acc", "Balanced acc."), ("acc", "Accuracy"), ("kappa", "Kappa")]
    show("models", pd.DataFrame({lab[m]: {k: d[m][k] for k, _ in met} for m in M}))
    pw = []
    for k, _ in met:
        blk = re.search(rf"\[{k}\]\n.*\n((?:.*\n){{3}})", s).group(1)
        for line in blk.strip().split("\n"):
            m = re.match(r"\s*(\S+) − (\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)", line)
            pw.append(dict(metric=k, a=m[1], b=m[2], diff=float(m[3]), lo=float(m[4]), hi=float(m[5]), p_holm=float(m[6])))
    pw = pd.DataFrame(pw); show("pairwise", pw.round(4))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.42})
    cols = [C["Point labels"], C["Filter"], C["Relabel"]]; ax = axs[0]; yb = np.arange(4)[::-1] * 1.0; off = [0.24, 0, -0.24]
    for i, m in enumerate(M):
        for j, (k, name) in enumerate(met):
            dots(ax, [yb[j] + off[i]], [d[m][k][0]], [d[m][k][1]], [d[m][k][2]], cols[i], "o", label=lab[m] if j == 0 else None, ms=3.2)
            ax.text(d[m][k][2] + 0.003, yb[j] + off[i], f"{d[m][k][0]:.3f}", va="center", fontsize=5.4)
    ax.set_yticks(yb); ax.set_yticklabels([n for _, n in met]); ax.set_xlim(0.72, 0.925); ax.set_xlabel("Score, 95% block-bootstrap CI")
    for yy in yb[:-1]: ax.axhline(yy - 0.5, c="#ddd", lw=0.4)
    ax.grid(axis="x", lw=0.3, alpha=0.5); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), handletextpad=0.1)
    cols = ["#333333", "#8172B3", "#937860"]; ax = axs[1]; comps = ["XGB_flat − RF_flat", "XGB_hier − RF_flat", "XGB_hier − XGB_flat"]; short = ["XGB flat − RF", "XGB hier. − RF", "XGB hier. − XGB flat"]
    for j, (k, name) in enumerate(met):
        g = pw[pw.metric == k]
        for i, cmp in enumerate(comps):
            r = g[(g.a + " − " + g.b) == cmp].iloc[0]; yy = yb[j] + off[i]
            dots(ax, [yy], [r["diff"]], [r.lo], [r.hi], cols[i], "D", label=short[i] if j == 0 else None, ms=2.8)
            ax.text(0.048, yy, f"{r.p_holm:.3f}", va="center", fontsize=5.6)
    ax.text(0.048, yb[0] + 0.55, r"$p_{\mathrm{Holm}}$", fontsize=6.0)
    for yy in yb[:-1]: ax.axhline(yy - 0.5, c="#ddd", lw=0.4)
    ax.axvline(0, c="k", lw=0.6); ax.set_yticks(yb); ax.set_yticklabels([n for _, n in met]); ax.set_xlim(-0.025, 0.058); ax.set_ylim(-0.5, 3.75)
    ax.set_xlabel(r"Difference (A $-$ B), 95% block-bootstrap CI"); ax.grid(axis="x", lw=0.3, alpha=0.5)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), handletextpad=0.1, columnspacing=0.8)
    axs[0].set_ylim(-0.5, 3.75)
    for a_, t in zip(axs, "ab"): a_.text(-0.02, -0.25, f"({t})", transform=a_.transAxes, fontsize=7.5, weight="bold")
    save(fig, "fig_r2_models.pdf")
    # ablation
    A = [("ABL_espectrais", "Spectral + topographic (216)"), ("ABL_embeddings", "Embeddings only (64)"), ("XGB_hier", "All features combined (280)")]
    show("ablation", pd.DataFrame({n: {k: d[m][k] for k in ["f1_macro", "bal_acc"]} for m, n in A}))
    fig, ax = plt.subplots(figsize=(W1, 1.45)); y = np.arange(3)[::-1]
    for i, (m, n) in enumerate(A):
        dots(ax, [y[i] + 0.12], [d[m]["f1_macro"][0]], [d[m]["f1_macro"][1]], [d[m]["f1_macro"][2]], "#4C72B0", "o", label="Macro-F1" if i == 0 else None)
        dots(ax, [y[i] - 0.12], [d[m]["bal_acc"][0]], [d[m]["bal_acc"][1]], [d[m]["bal_acc"][2]], "#DD8452", "s", label="Balanced acc." if i == 0 else None)
        ax.text(d[m]["f1_macro"][2] + 0.002, y[i] + 0.12, f"{d[m]['f1_macro'][0]:.3f}", va="center", fontsize=5.8)
        ax.text(d[m]["bal_acc"][2] + 0.002, y[i] - 0.12, f"{d[m]['bal_acc'][0]:.3f}", va="center", fontsize=5.8)
    ax.set_yticks(y); ax.set_yticklabels([n for _, n in A]); ax.set_xlim(0.70, 0.81); ax.set_xlabel("Score, 95% block-bootstrap CI")
    ax.grid(axis="x", lw=0.3, alpha=0.5); ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    save(fig, "fig_r2_ablation.pdf")


if __name__ == "__main__":
    for f in [fig_hierarchy, fig_pipeline1, fig_threshold, fig_purity_range, fig_perclass_full, fig_strategies, fig_manual, fig_audit, fig_models]:
        f()
