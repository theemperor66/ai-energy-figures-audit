"""Robustness and extension analyses (added in the December 2026 revision).
Reads the same inputs as scripts 02-04 and writes
  src/fig/macros_robust.tex, src/fig/table_rank.tex, src/fig/table_calib.tex, src/fig/table_vintage.tex,
  src/fig/robustness.pdf, analysis/robustness.json
Run after 02, 03 and 04.
(A) Fischer data: cluster-bootstrap CIs, out-of-sample calibration, coverage of a flat multiplier, ranking resolution with a meter-vs-meter control.
(B) Hugging Face audit: author-level robustness of the CodeCarbon match and a chance-level baseline.
(C) CodeCarbon grid-intensity drift: distribution over all countries and the number of distinct data vintages."""
import glob, os, json, re
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "fig")
rng = np.random.default_rng(20261214)
M = {}          # macro name -> formatted value
J = {}          # everything, for robustness.json
def mac(name, val, fmt): M[name] = format(val, fmt)

# ------------------------------------------------------------------ (A) Fischer data
files = sorted(glob.glob(os.path.join(HERE, "data", "*_2026-05-1*.csv")))
raw = pd.concat([pd.read_csv(f).assign(_file=os.path.basename(f)) for f in files], ignore_index=True)
d = raw.rename(columns=lambda c: c.split(".", 1)[1] if "." in c else c)
d["setting"] = np.where(d["dataset"].str.contains("Puffin"), "LG", np.where(d["architecture"].str.contains("NVIDIA"), "VG", "VC"))
d["P_cc"] = d["power_draw_total"] / d["running_time_total"]
d["P_m"] = d["power_draw_total_gt"] / d["running_time_total_gt"]
d["E_cc"], d["E_m"] = d["power_draw_total"], d["power_draw_total_gt"]
d["rel"] = (d["E_cc"] - d["E_m"]) / d["E_m"] * 100
d["cfg"] = d.groupby(["setting", "model", "batchsize", "temperature"], dropna=False).ngroup()
d["rep"] = d.groupby("cfg")["_file"].rank(method="dense").astype(int)
assert d.groupby("cfg").size().eq(3).all() and len(d) == 480
d["glitch"] = (d.setting == "LG") & (d.rel > 0)             # the single run in which CodeCarbon over-estimates
NAMES = {"VG": "Vision, GPU", "VC": "Vision, CPU", "LG": "Language, GPU"}

def ts(x, y):
    r = stats.theilslopes(y, x); return r[1], r[0]              # offset a, slope b
def rmse(e): return float(np.sqrt(np.mean(np.square(e))))

# A1 cluster bootstrap (3 repetitions of a configuration are near-duplicates, so resample configurations)
A1 = {}
for s, g in d.groupby("setting"):
    x, y, cl = g.P_cc.values, g.P_m.values, g.cfg.values
    ucl = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in ucl}
    B = []
    for _ in range(2000):
        ii = np.concatenate([idx[c] for c in rng.choice(ucl, len(ucl), replace=True)])
        B.append(ts(x[ii], y[ii]))
    B = np.array(B)
    A1[s] = dict(b_lo=np.percentile(B[:, 1], 2.5), b_hi=np.percentile(B[:, 1], 97.5), a_lo=np.percentile(B[:, 0], 2.5), a_hi=np.percentile(B[:, 0], 97.5), n_cfg=len(ucl))
    for nm, k in [("BLo", "b_lo"), ("BHi", "b_hi")]: mac(f"R{s}{nm}", A1[s][k], ".2f")
    for nm, k in [("ALo", "a_lo"), ("AHi", "a_hi")]: mac(f"R{s}{nm}", A1[s][k], ".1f")
J["bootstrap"] = A1

# A2 out-of-sample calibration of the two-parameter correction (clean = without the single glitch run)
c = d[~d.glitch]
def abs_err(g, a, b): return np.abs((a + b * g.P_cc.values - g.P_m.values) / g.P_m.values * 100)
rows, A2 = [], {}
for s, g in c.groupby("setting"):
    own = np.concatenate([abs_err(g[g.model == m], *ts(g[g.model != m].P_cc.values, g[g.model != m].P_m.values)) for m in g.model.unique()])
    oth = c[c.setting != s]; a_o, b_o = ts(oth.P_cc.values, oth.P_m.values); tr = abs_err(g, a_o, b_o)
    unc = np.abs((g.P_cc - g.P_m) / g.P_m * 100).values; flat = np.abs((1.35 * g.P_cc - g.P_m) / g.P_m * 100).values
    A2[s] = dict(unc=unc, flat=flat, own=own, transfer=tr)
    for nm, v in [("Unc", unc), ("Flat", flat), ("Own", own), ("Trans", tr)]:
        mac(f"R{s}{nm}Med", np.median(v), ".1f"); mac(f"R{s}{nm}Pn", np.percentile(v, 90), ".1f"); mac(f"R{s}{nm}Max", v.max(), ".0f")
    rows.append(f"{NAMES[s]} & {np.median(unc):.1f} / {np.percentile(unc,90):.0f} & {np.median(flat):.1f} / {np.percentile(flat,90):.0f} & {np.median(own):.1f} / {np.percentile(own,90):.1f} & {np.median(tr):.1f} / {np.percentile(tr,90):.1f}\\\\")
open(os.path.join(OUT, "table_calib.tex"), "w").write("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n& \\multicolumn{4}{c}{median / 90th percentile of $|$error$|$ in wall power [\\%]}\\\\\n\\cmidrule(l){2-5}\nSetting & uncorrected & flat $\\times1.35$ & affine, same setting & affine, other settings\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
J["calibration"] = {s: {k: [float(np.median(v)), float(np.percentile(v, 90)), float(v.max())] for k, v in dd.items()} for s, dd in A2.items()}

# in-sample RMSE of ratio vs affine model for Language/GPU without the single glitch run
gl = d[(d.setting == "LG") & ~d.glitch]; k_ = (gl.P_cc * gl.P_m).sum() / (gl.P_cc ** 2).sum(); a_, b_ = ts(gl.P_cc.values, gl.P_m.values)
mac("RLGRmseRatioClean", rmse(gl.P_m - k_ * gl.P_cc), ".1f"); mac("RLGRmseAffClean", rmse(gl.P_m - (a_ + b_ * gl.P_cc)), ".1f")
# within-setting Spearman correlation between wall power and signed relative error (the pooled value could be a between-setting artefact)
for s, g in d.groupby("setting"): mac(f"R{s}RhoLoad", stats.spearmanr(g.P_m, g.rel).correlation, ".2f")
# regression dilution: share of the variance of the tracker value that is run-to-run noise within a configuration (upper bound of the slope attenuation)
att = {}
for s, g in c.groupby("setting"):
    att[s] = g.groupby("cfg").P_cc.var(ddof=1).mean() / g.P_cc.var(ddof=1) * 100
    mac(f"R{s}Att", att[s], ".2f")
mac("RAttMax", max(att.values()), ".1f")
# slope under a second estimator (ordinary least squares, glitch run excluded) and Theil-Sen on the CPU subset by batch size
for s, g in d[~d.glitch].groupby("setting"): mac(f"R{s}Ols", stats.linregress(g.P_cc, g.P_m).slope, ".2f")
for bs, g in d[(d.setting == "VC")].groupby("batchsize"): w_ = {4: "Four", 16: "Sixteen"}[int(bs)]; mac(f"RVCTsBs{w_}", ts(g.P_cc.values, g.P_m.values)[1], ".2f"); mac(f"RVCOlsBs{w_}", stats.linregress(g.P_cc, g.P_m).slope, ".2f")
# the CPU slope is identified by few leverage points: local slope inside the narrow window where most batch-size-16 runs lie
b16 = d[(d.setting == "VC") & (d.batchsize == 16)]; bulk = b16[b16.P_cc >= 150]
b4 = d[(d.setting == "VC") & (d.batchsize == 4) & (d.P_cc >= 150)]
mac("RVCBulkFourTs", ts(b4.P_cc.values, b4.P_m.values)[1], ".2f"); mac("RVCBulkFourOls", stats.linregress(b4.P_cc, b4.P_m).slope, ".2f")
mac("RVCTsNoMn", ts(d[(d.setting == "VC") & (d.batchsize == 4) & ~d.model.isin(["MobileNetV3Small", "MobileNetV3Large"])].P_cc.values, d[(d.setting == "VC") & (d.batchsize == 4) & ~d.model.isin(["MobileNetV3Small", "MobileNetV3Large"])].P_m.values)[1], ".2f")
mac("RVCBulkTs", ts(bulk.P_cc.values, bulk.P_m.values)[1], ".2f"); mac("RVCBulkOls", stats.linregress(bulk.P_cc, bulk.P_m).slope, ".2f")
mac("RVCBulkLo", np.percentile(b16.P_cc, 10), ".0f"); mac("RVCBulkHi", np.percentile(b16.P_cc, 90), ".0f"); mac("RVCBulkShare", np.mean((b16.P_cc >= 200) & (b16.P_cc <= 250)) * 100, ".0f")
# A3 coverage of a flat multiplier E_wall / E_tool
d["mult"] = d.E_m / d.E_cc
mac("RCovAll", (d.mult.between(1.2, 1.5)).mean() * 100, ".0f")
for s, g in d.groupby("setting"): mac(f"RCov{s}", g.mult.between(1.2, 1.5).mean() * 100, ".0f")
mac("RCovWide", d.mult.between(1.1, 2.0).mean() * 100, ".1f"); mac("RNinWide", int(d.mult.between(1.1, 2.0).sum()), "d")
for s, g in d[~d.glitch].groupby("setting"):
    c1 = np.median(g.P_m - g.P_cc); mac(f"R{s}RmseOff", rmse(g.P_m - (g.P_cc + c1)), ".1f"); mac(f"R{s}OffC", c1, ".0f")
mac("RMultLo", np.percentile(d.mult, 5), ".2f"); mac("RMultHi", np.percentile(d.mult, 95), ".2f"); mac("RMultMin", d.mult.min(), ".2f"); mac("RMultMax", d.mult.max(), ".2f")
mac("RNabove", int((d.mult > 1.5).sum()), "d"); mac("RNbelow", int((d.mult < 1.2).sum()), "d")

# A4 ranking resolution: energy per task, tracker ordering vs a single meter replicate; control = meter replicate vs meter replicate
d["den"] = np.where(d.setting == "LG", d["n_tokens_out"], d["n_samples"])
d["ec"], d["em"] = d.E_cc / d.den, d.E_m / d.den
BINS = [0, .02, .05, .10, .20, .40, 1e9]; BL = ["<2", "2--5", "5--10", "10--20", "20--40", ">40"]
A4 = {}
for s, g in d.groupby("setting"):
    pc, pm = g.pivot(index="cfg", columns="rep", values="ec"), g.pivot(index="cfg", columns="rep", values="em")
    i, j = np.triu_indices(len(pc), 1); mean_m = pm.mean(axis=1).values
    gap = np.abs(mean_m[i] - mean_m[j]) / np.minimum(mean_m[i], mean_m[j])
    at, am = np.zeros(len(i)), np.zeros(len(i)); k = 0
    for r in (1, 2, 3):
        for r2 in (1, 2, 3):
            if r == r2: continue
            ref = np.sign(pm[r2].values[i] - pm[r2].values[j])
            at += np.sign(pc[r].values[i] - pc[r].values[j]) == ref; am += np.sign(pm[r].values[i] - pm[r].values[j]) == ref; k += 1
    at, am = at / k, am / k; b = np.digitize(gap, BINS[1:-1])
    A4[s] = dict(tr=[at[b == q].mean() * 100 for q in range(6)], me=[am[b == q].mean() * 100 for q in range(6)], n=[int((b == q).sum()) for q in range(6)],
                 all_tr=at.mean() * 100, all_me=am.mean() * 100)
    mac(f"R{s}RankAll", at.mean() * 100, ".1f"); mac(f"R{s}RankAllMe", am.mean() * 100, ".1f")
    for q in range(6): mac(f"R{s}Rk{'abcdef'[q]}", A4[s]["tr"][q], ".0f"); mac(f"R{s}Mk{'abcdef'[q]}", A4[s]["me"][q], ".0f")
rows = []
for q in range(6):
    cells = " & ".join(f"{A4[s]['tr'][q]:.0f} & {A4[s]['me'][q]:.0f}" for s in ("VG", "VC", "LG"))
    rows.append(f"{BL[q]} & {cells} & {sum(A4[s]['n'][q] for s in A4)}\\\\")
open(os.path.join(OUT, "table_rank.tex"), "w").write("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\nDifference on the meter [\\%] & \\multicolumn{2}{c}{Vision, GPU} & \\multicolumn{2}{c}{Vision, CPU} & \\multicolumn{2}{c}{Language, GPU} & pairs\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n & tracker & meter & tracker & meter & tracker & meter & \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
J["ranking"] = A4

# ------------------------------------------------------------------ (B) Hugging Face audit
hf = json.load(open(os.path.join(HERE, "data", "hf_co2_eq_emissions_2026-12-13.json")))
tab = pd.read_csv(os.path.join(HERE, "codecarbon_ci_by_version.csv")); vals = np.sort(tab.ci.dropna().unique())
def match(v, tol=0.05):
    i = np.searchsorted(vals, v); lo, hi = vals[max(i - 1, 0)], vals[min(i, len(vals) - 1)]; return min(abs(v - lo), abs(v - hi)) < tol
EMPTY = {"", "unknown", "n/a", "na", "none", "not specified", "null", "-", "?", "unspecified"}
def present(dd, k): v = dd.get(k); return v is not None and str(v).strip().lower() not in EMPTY
rows, n_all, n_only, n_only_auto = [], 0, 0, 0
for m in hf:
    if re.search(r"tds-ga|tds-carbon|carbon-card", m["id"], re.I): continue
    cc_ = m["co2"]; dd = cc_ if isinstance(cc_, dict) else {"emissions": cc_}
    tags = [t.lower() for t in (m.get("tags") or [])]; auto = any("autotrain" in t for t in tags) or "autotrain" in m["id"].lower()
    n_all += 1
    if not any(present(dd, k) for k in ["source", "training_type", "geographical_location", "hardware_used", "energy_consumed"]) and not (present(dd, "hours_used") or present(dd, "training_time")):
        n_only += 1; n_only_auto += auto
    try: em, en = float(dd.get("emissions")), float(dd.get("energy_consumed"))
    except (TypeError, ValueError): continue
    if em > 0 and en > 0: rows.append((m["id"].split("/")[0], em / en))
C = pd.DataFrame(rows, columns=["author", "ci"]); C["match"] = C.ci.map(match)
A = C.groupby("author").agg(n=("ci", "size"), frac=("match", "mean"))
null = np.mean([np.mean([match(v * rng.uniform(0.7, 1.4)) for v in C.ci]) for _ in range(300)])
mac("BNci", len(C), "d"); mac("BMatchPct", C.match.mean() * 100, ".0f"); mac("BTopAuthShare", A.n.max() / A.n.sum() * 100, ".0f"); mac("BNauthors", len(A), "d")
mac("BAuthAny", int((A.frac > 0).sum()), "d"); mac("BAuthAll", int((A.frac == 1).sum()), "d"); mac("BAuthMaj", int((A.frac >= .5).sum()), "d"); mac("BNullPct", null * 100, ".0f")
n_iso, n_ver = [], []
for v in C[C.match].ci:
    hit = tab[(tab.ci - v).abs() < 0.05]; n_iso.append(hit.iso.nunique()); n_ver.append(hit.version.nunique())
mac("BOneCountry", int(np.sum(np.array(n_iso) == 1)), "d"); mac("BNmatch", len(n_iso), "d"); mac("BMedVers", int(np.median(n_ver)), "d")
ne_hw = {(m["co2"].get("cpu_model"), round(float(m["co2"].get("ram_total_size")), 1), m["co2"].get("hardware_used"), m["co2"].get("on_cloud"))
         for m in hf if isinstance(m["co2"], dict) and m["id"].startswith("tomaarsen/") and "3090" in str(m["co2"].get("hardware_used")) and m["co2"].get("energy_consumed") is not None and m["co2"].get("ram_total_size") is not None}
mac("NeNdistinctHw", len(ne_hw), "d")
mac("BOnlyAutoShare", n_only_auto / n_only * 100, ".0f"); mac("BOnlyN", n_only, "d")
# sensitivity of the "number only" share to zero-download cards (the name rule for synthetic cards cannot catch all of them)
n_nz = n_only_nz = 0
for m in hf:
    if re.search(r"tds-ga|tds-carbon|carbon-card", m["id"], re.I) or not (m.get("downloads") or 0) == 0 and False: continue
    if (m.get("downloads") or 0) == 0: continue
    cc_ = m["co2"]; dd = cc_ if isinstance(cc_, dict) else {"emissions": cc_}; n_nz += 1
    n_only_nz += not (any(present(dd, k) for k in ["source", "training_type", "geographical_location", "hardware_used", "energy_consumed"]) or present(dd, "hours_used") or present(dd, "training_time"))
mac("BNoZeroN", n_nz, ",d"); mac("BOnlyNoZeroPct", n_only_nz / n_nz * 100, ".0f")
J["hf"] = dict(n=len(C), match=float(C.match.mean()), null=float(null), authors=len(A))

# ------------------------------------------------------------------ (C) CodeCarbon CI drift over all countries
tab["vk"] = tab.version.map(lambda v: tuple(int(x) for x in v.split(".")))
S = []
for iso, g in tab.groupby("iso"):
    g = g.sort_values("vk"); ci = g.ci.values
    if len(ci) >= 2 and ci.min() > 0: S.append((iso, len(ci), ci.min(), ci.max(), (ci.max() / ci.min() - 1) * 100, ci.max() - ci.min(), (g.ci.values[-1] / g.ci.values[0] - 1) * 100))
S = pd.DataFrame(S, columns=["iso", "n", "lo", "hi", "span", "abs", "first_last"])
mac("DNcountries", len(S), "d"); mac("DMedSpan", S.span.median(), ".0f"); mac("DShareTen", (S.span > 10).mean() * 100, ".0f"); mac("DShareFifty", (S.span > 50).mean() * 100, ".0f")
mac("DNFifty", int((S.span > 50).sum()), "d"); mac("DMedAbs", S["abs"].median(), ".0f"); mac("DMaxAbs", S["abs"].max(), ".0f")
mac("DSWESpan", S.set_index("iso").loc["SWE", "span"], ".0f"); mac("DSWELo", S.set_index("iso").loc["SWE", "lo"], ".0f"); mac("DSWEHi", S.set_index("iso").loc["SWE", "hi"], ".0f")
# distinct data vintages: releases at which any national value changed
fp = pd.Series({v: hash(tuple(zip(g.sort_values('iso').iso, g.sort_values('iso').ci.round(3)))) for v, g in tab.groupby('version')})
order = sorted(fp.index, key=lambda v: tuple(int(x) for x in v.split(".")))
chg = [order[0]] + [v for p, v in zip(order, order[1:]) if fp[p] != fp[v]]
mac("DNvint", len(chg), "d")
vt = []
for v in chg:
    g = tab[tab.version == v]; yr = int(g.set_index("iso").data_year.get("DEU", 0))
    vt.append((v, g.released.iloc[0][:7], yr, g.set_index("iso").ci.get("DEU", np.nan), g.set_index("iso").ci.get("NLD", np.nan), g.set_index("iso").ci.get("FRA", np.nan)))
open(os.path.join(OUT, "table_vintage.tex"), "w").write("\\begin{tabular}{@{}lccrrr@{}}\n\\toprule\nFirst release & Month & Data year & DEU & NLD & FRA\\\\\n\\midrule\n" +
    "\n".join(f"{v} & {mth} & {yr} & {de:.0f} & {nl:.0f} & {fr:.0f}\\\\" for v, mth, yr, de, nl, fr in vt) + "\n\\bottomrule\n\\end{tabular}\n")
J["drift"] = dict(n=len(S), med=float(S.span.median()), vintages=chg, top=S.sort_values("span", ascending=False).head(6).round(1).to_dict("records"))

# resolution of the reference meter: all wall-meter energies are integer multiples of a fixed step
ei = np.round(d.E_m.values).astype(np.int64); step = int(np.gcd.reduce(ei))
mac("RGtStep", step, "d"); mac("RGtMinE", d.E_m.min() / 1000, ".1f"); mac("RGtRelRes", step / d.E_m.min() * 100, ".2f")
# ------------------------------------------------------------------ outputs
with open(os.path.join(OUT, "macros_robust.tex"), "w") as f:
    for k, v in M.items(): f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
json.dump(J, open(os.path.join(HERE, "robustness.json"), "w"), indent=1, default=float)

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
cols = {"VG": "#0072B2", "VC": "#E69F00", "LG": "#009E73"}; xs = np.arange(6)
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1.0]))
ax = axes[0]
for s in ("VG", "VC", "LG"):
    ax.plot(xs, A4[s]["tr"], marker={"VG": "o", "VC": "s", "LG": "^"}[s], ms=3.2, lw=1.2, color=cols[s], label=NAMES[s] + " (tracker)"); ax.plot(xs, A4[s]["me"], ls=":", lw=1.1, color=cols[s])
ax.set_xticks(xs); ax.set_xticklabels(["<2", "2-5", "5-10", "10-20", "20-40", ">40"], fontsize=6.8); ax.set_ylim(45, 102)
ax.set_xlabel("energy per task differs by [%] (meter)"); ax.set_ylabel("pairs ordered like a meter run [%]"); ax.legend(frameon=False, fontsize=6.0, loc="lower right")
ax.set_title("(a) Ranking resolution (dotted: meter vs. meter)", fontsize=7.6)
ax = axes[1]; w = 0.2
for q, (k, lab) in enumerate([("unc", "uncorrected"), ("flat", "flat 1.35x"), ("own", "affine, same setting"), ("transfer", "affine, other settings")]):
    ax.bar(np.arange(3) + (q - 1.5) * w, [np.median(A2[s][k]) for s in ("VG", "VC", "LG")], width=w, color=["#9a9a9a", "#d9d9d9", "#0072B2", "#8fc4e6"][q], hatch=["", "//", "", ".."][q], label=lab, edgecolor="black", lw=0.4)
ax.set_xticks(np.arange(3)); ax.set_xticklabels(["Vision\nGPU", "Vision\nCPU", "Language\nGPU"], fontsize=6.8); ax.set_ylabel("median |error| of wall power [%]")
ax.legend(frameon=False, fontsize=6.0, loc="upper right"); ax.set_title("(b) Correction of the tracker value, out of sample", fontsize=7.6)
for a in axes: a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(OUT, "robustness.pdf"), bbox_inches="tight")
fig, ax = plt.subplots(figsize=(3.6, 2.2))
ax.hist(np.clip(S.span, 0, 150), bins=np.arange(0, 155, 10), color="#9aa5b8", edgecolor="white", lw=0.4)
for iso, c_ in [("NLD", "#E69F00"), ("DEU", "#0072B2")]:
    v = S.set_index("iso").loc[iso, "span"]; ax.axvline(v, color=c_, lw=1.1); ax.text(v + 2, ax.get_ylim()[1] * (0.92 if iso == "NLD" else 0.8), iso, color=c_, fontsize=7)
ax.set_xlabel("max/min $-$ 1 across 59 releases [%] (clipped at 150)"); ax.set_ylabel("countries")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "drift_all.pdf"), bbox_inches="tight")
print("ok")
