"""Re-analysis of the public ground-truth data of Fischer (2025/2026), github.com/raphischer/ai-energy-validation.
Fits the affine relation P_meter = a + b * P_codecarbon per setting and writes LaTeX macros plus figure data."""
import glob, os, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "fig")
files = sorted(glob.glob(os.path.join(HERE, "data", "*_2026-05-1*.csv")))
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
d = d.rename(columns=lambda c: c.split(".", 1)[1] if "." in c else c)
d["domain"] = np.where(d["dataset"].str.contains("Puffin"), "Language", "Vision")
d["proc"] = np.where(d["architecture"].str.contains("NVIDIA"), "GPU", "CPU")
d["setting"] = d["domain"] + " / " + d["proc"]
d["E_cc"], d["E_m"] = d["power_draw_total"], d["power_draw_total_gt"]          # Ws
d["P_cc"] = d["E_cc"] / d["running_time_total"]
d["P_m"] = d["E_m"] / d["running_time_total_gt"]
d["rel"] = (d["E_cc"] - d["E_m"]) / d["E_m"] * 100
d["gap"] = d["P_m"] - d["P_cc"]

res = {}
for s, g in d.groupby("setting"):
    lr = stats.linregress(g["P_cc"], g["P_m"])
    ts = stats.theilslopes(g["P_m"], g["P_cc"], alpha=0.95)
    # ratio model (P_m = k P_cc) vs affine model: compare residual std
    k = (g["P_m"] * g["P_cc"]).sum() / (g["P_cc"] ** 2).sum()
    rmse_ratio = np.sqrt(((g["P_m"] - k * g["P_cc"]) ** 2).mean())
    rmse_aff = np.sqrt(((g["P_m"] - (ts[1] + ts[0] * g["P_cc"])) ** 2).mean())
    resid = g["P_m"] - (ts[1] + ts[0] * g["P_cc"])
    n_out = int((np.abs(resid) > 50).sum())
    res[s] = dict(n=len(g), a=ts[1], b=ts[0], b_lo=ts[2], b_hi=ts[3], a_ols=lr.intercept, b_ols=lr.slope, r2=lr.rvalue**2, n_out=n_out,
                  rel_med=g["rel"].median(), rel_q1=g["rel"].quantile(.25), rel_q3=g["rel"].quantile(.75),
                  rel_min=g["rel"].min(), rel_max=g["rel"].max(), gap_med=g["gap"].median(),
                  pcc_min=g["P_cc"].min(), pcc_max=g["P_cc"].max(), pm_min=g["P_m"].min(), pm_max=g["P_m"].max(),
                  rmse_ratio=rmse_ratio, rmse_aff=rmse_aff, k=k)
grp = d.groupby(["setting", "model", "batchsize", "temperature"], dropna=False)
cv_m = grp["E_m"].agg(lambda x: x.std() / x.mean() * 100).median()
cv_cc = grp["E_cc"].agg(lambda x: x.std() / x.mean() * 100).median()
# share of runs with |error| > 15 %
share15 = (d["rel"].abs() > 15).mean() * 100
neg = d[d["rel"] < 0]
ratio_lo, ratio_hi = 1 + neg["rel"].min() / 100, 1 + neg["rel"].max() / 100
n_over = int((d["rel"] > 0).sum())
# correlation of energies (ranking preserved?)
rho = stats.spearmanr(d["E_cc"], d["E_m"]).correlation
# error versus measured power (does relative error shrink with load?)
rho_err_load = stats.spearmanr(d["P_m"], d["rel"]).correlation
json.dump(dict(ratio_lo=ratio_lo, ratio_hi=ratio_hi, n_over=n_over, res=res, cv_m=cv_m, cv_cc=cv_cc, n=len(d), share15=share15, rho=rho, rho_err_load=rho_err_load),
          open(os.path.join(HERE, "fischer_reanalysis.json"), "w"), indent=1, default=float)

# ---------- LaTeX macros
def m(name, val, fmt):
    return "\\newcommand{\\%s}{%s}\n" % (name, format(val, fmt))
key = {"Vision / GPU": "VG", "Vision / CPU": "VC", "Language / GPU": "LG"}
with open(os.path.join(OUT, "macros_fischer.tex"), "w") as f:
    f.write(m("FNruns", len(d), "d")); f.write(m("FRatioLo", ratio_lo, ".2f")); f.write(m("FRatioHi", ratio_hi, ".2f")); f.write(m("FNover", n_over, "d")); f.write(m("FNunder", len(d) - n_over, "d"))
    f.write(m("FcvMeter", cv_m, ".1f")); f.write(m("FcvCC", cv_cc, ".1f"))
    f.write(m("FshareFifteen", share15, ".0f")); f.write(m("Frho", rho, ".3f")); f.write(m("FrhoErrLoad", rho_err_load, ".2f"))
    for s, k in key.items():
        r = res[s]
        for nm, v, fm in [("N", r["n"], "d"), ("A", r["a"], ".1f"), ("B", r["b"], ".2f"), ("Blo", r["b_lo"], ".2f"), ("Bhi", r["b_hi"], ".2f"), ("Bols", r["b_ols"], ".2f"), ("Aols", r["a_ols"], ".0f"), ("Nout", r["n_out"], "d"),
                          ("Rsq", r["r2"], ".3f"), ("RelMed", r["rel_med"], ".1f"), ("RelQa", r["rel_q1"], ".1f"), ("RelQc", r["rel_q3"], ".1f"),
                          ("RelMin", r["rel_min"], ".1f"), ("RelMax", r["rel_max"], ".1f"), ("GapMed", r["gap_med"], ".0f"),
                          ("PccMin", r["pcc_min"], ".0f"), ("PccMax", r["pcc_max"], ".0f"), ("RmseRatio", r["rmse_ratio"], ".1f"), ("RmseAff", r["rmse_aff"], ".1f"), ("K", r["k"], ".3f")]:
            f.write(m(f"F{k}{nm}", v, fm))

# ---------- Figure: measured vs CodeCarbon power, with affine fits and identity
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw=dict(width_ratios=[1.15, 1]))
cols = {"Vision / GPU": "#0072B2", "Vision / CPU": "#E69F00", "Language / GPU": "#009E73"}  # Okabe-Ito (colour-blind safe)
mk = {"Vision / GPU": "o", "Vision / CPU": "s", "Language / GPU": "^"}
ax = axes[0]
for s, g in d.groupby("setting"):
    ax.scatter(g["P_cc"], g["P_m"], s=7, alpha=.55, color=cols[s], marker=mk[s], lw=0, label=s)
    xs = np.linspace(g["P_cc"].min(), g["P_cc"].max(), 10); r = res[s]
    ax.plot(xs, r["a"] + r["b"] * xs, color=cols[s], lw=1.1)
out = d[(d.setting == "Language / GPU") & (d.rel > 0)]
for _, o in out.iterrows():
    ax.annotate("phi4:14b run\n(tracker 702 W)", (o.P_cc, o.P_m), xytext=(470, 250), fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
lim = [0, 760]
ax.plot(lim, lim, ls="--", color="0.45", lw=0.8, label="identity")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Power reported by CodeCarbon [W]"); ax.set_ylabel("Power measured at the wall [W]")
ax.legend(frameon=False, fontsize=7.2, loc="upper left", handletextpad=0.3, markerscale=2.2)
ax.set_title("(a) Wall vs. tracker power (480 runs, Theil-Sen fits)", fontsize=8.5)
ax = axes[1]
order = ["Vision / GPU", "Vision / CPU", "Language / GPU"]
data = [d.loc[d.setting == s, "rel"] for s in order]
bp = ax.boxplot(data, vert=True, widths=0.5, patch_artist=True, showfliers=True, flierprops=dict(markersize=2.5, alpha=.5))
for patch, s in zip(bp["boxes"], order):
    patch.set_facecolor(cols[s]); patch.set_alpha(.35)
for med in bp["medians"]: med.set_color("black")
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["Vision\nGPU", "Vision\nCPU", "Language\nGPU"])
ax.axhline(0, color="0.45", ls="--", lw=0.8)
ax.set_ylabel("Relative error of CodeCarbon [%]")
ax.set_title("(b) Distribution of the relative error", fontsize=8.5)
for a_ in axes:
    a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False)
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(OUT, "fischer_affine.pdf"), bbox_inches="tight")
print(json.dumps({s: {k: round(v, 3) for k, v in r.items()} for s, r in res.items()}, indent=1))
print("cv_m %.2f cv_cc %.2f share15 %.1f rho %.4f rho_err_load %.2f" % (cv_m, cv_cc, share15, rho, rho_err_load))
