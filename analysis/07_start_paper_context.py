"""Start-paper findings in perspective: compares two measurement campaigns of the same workstation and decomposes the absolute error.
(A) The repository of the start paper holds two measurement campaigns of the same workstation: September 2025 (folder results/old_logs, before the preprint of
    26 Sep 2025; reference = camera-read energy meter) and May 2026 (results/*.csv, the public data analysed in the other scripts; reference = smart socket).
    Compare their relative errors.
(B) Decompose the absolute error per sample (the start paper's unit) into power gap x runtime and check which of its takeaways hold in relative terms.
(C) Independent data: Aquino-Britez et al. (2025, Table 7): size of the gap and whether a slope can be estimated; Bouza et al. (2023, Tables 10-12): static calculator vs usage factor.
Writes src/fig/macros_context.tex and src/fig/table_findings_data.json. Needs network access once (old_logs are cached in data/old_logs)."""
import glob, io, json, os, urllib.request
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "src", "fig")
CACHE = os.path.join(HERE, "data", "old_logs"); os.makedirs(CACHE, exist_ok=True)
BASE = "https://raw.githubusercontent.com/raphischer/ai-energy-validation/e9bb6bc112096e960ad3516925645c64faccdedf/results/old_logs/"   # pinned, see 00_fetch_data.py
RUNS = ["imagenet_120_2025-09-12_09-25-19", "imagenet_120_2025-09-17_03-24-31", "imagenet_120_2025-09-18_20-51-17",
        "ollama_900_2025-09-12_15-10-06", "ollama_900_2025-09-16_16-25-17", "ollama_900_2025-09-18_09-52-13"]
M = {}
def mac(name, val, fmt): M[name] = format(val, fmt)
def fetch(name):
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        req = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0 (seminar reproduction)"})
        open(p, "wb").write(urllib.request.urlopen(req, timeout=90).read())
    return pd.read_csv(p)
def strip(df): return df.rename(columns=lambda c: c.split(".", 1)[1] if "." in c else c)
def setting(df):
    return np.where(df["dataset"].astype(str).str.contains("Puffin"), "LG", np.where(df["architecture"].astype(str).str.contains("NVIDIA"), "VG", "VC"))
def rmse(e): return float(np.sqrt(np.mean(np.square(e))))

# ---------- (A) two campaigns ----------
old = []
for r in RUNS:
    main, ia = strip(fetch(r + ".csv")), fetch(r + "_image_analysis.csv")
    ia["run_id"] = ia["Unnamed: 0"].str.extract(r"/([0-9a-f]{32})_capture_")[0]; ia["kind"] = ia["Unnamed: 0"].str.extract(r"capture_(start|stop)")[0]
    piv = ia.pivot_table(index="run_id", columns="kind", values="value", aggfunc="first")
    old.append(main.merge(piv, left_on="run_id", right_index=True, how="inner"))
O = pd.concat(old, ignore_index=True); O["setting"] = setting(O)
O["E_m"] = (O["stop"] - O["start"]) * 3.6e6; O["E_cc"] = O["power_draw_total"]            # Ws
O = O[O.E_m > 0].copy(); O["rel"] = (O.E_cc - O.E_m) / O.E_m * 100
files = sorted(glob.glob(os.path.join(HERE, "data", "*_2026-05-1*.csv")))
N = strip(pd.concat([pd.read_csv(f) for f in files], ignore_index=True)); N["setting"] = setting(N)
N["E_cc"], N["E_m"] = N.power_draw_total, N.power_draw_total_gt; N["rel"] = (N.E_cc - N.E_m) / N.E_m * 100
mac("KSepN", len(O), "d"); mac("KSepRes", np.median(3600 / O.E_m) * 100, ".0f")
for s in ("VG", "VC", "LG"):
    mac(f"KSep{s}Med", O[O.setting == s].rel.median(), ".0f"); mac(f"KMay{s}Med", N[N.setting == s].rel.median(), ".0f")
def cfg(df, pre):
    g = df[df.setting != "LG"].groupby(["setting", "model", "batchsize"]).apply(lambda x: (x.E_cc.sum() - x.E_m.sum()) / x.E_m.sum() * 100, include_groups=False)
    return g.rename(pre)
pair = pd.concat([cfg(O, "sep"), cfg(N, "may")], axis=1).dropna().reset_index(); pair["d"] = pair.may - pair.sep
rng = np.random.default_rng(11)
for s, g in pair.groupby("setting"):
    bt = rng.choice(g.d.values, (4000, len(g))).mean(axis=1)
    mac(f"KShift{s}", g.d.mean(), ".0f"); mac(f"KShift{s}Lo", np.percentile(bt, 2.5), ".0f"); mac(f"KShift{s}Hi", np.percentile(bt, 97.5), ".0f"); mac(f"KShift{s}Rho", stats.spearmanr(g.sep, g.may).correlation, ".2f")
mac("KMayPinned", int((N["mlflow.source.git.commit"] == "7e69f4af5b9b5ce6bd77fca6978f53af9fd3773f").sum()), "d")

# ---------- (B) absolute error per sample = power gap x runtime ----------
V = N[(N.setting != "LG") & ~((N.setting == "LG"))].copy()
V["P_cc"], V["P_m"] = V.E_cc / V.running_time_total, V.E_m / V.running_time_total_gt
V["err_ps"] = (V.E_m - V.E_cc) / V.n_samples; V["t_ps"] = V.running_time_total / V.n_samples; V["gap"] = V.P_m - V.P_cc
for s, g in V.groupby("setting"):
    mac(f"K{s}RhoT", stats.spearmanr(g.err_ps, g.t_ps).correlation, ".2f")
    pm = g.groupby("model").agg(gap=("gap", "median"), t=("t_ps", "mean"), e=("err_ps", "mean"))
    mac(f"K{s}GapSpread", pm.gap.max() / pm.gap.min(), ".1f"); mac(f"K{s}TSpread", pm.t.max() / pm.t.min(), ".0f")
cpu, gpu = V[V.setting == "VC"].groupby("model"), V[V.setting == "VG"].groupby("model")
ratio = (cpu.err_ps.mean() / gpu.err_ps.mean()).dropna()
mac("KAbsRatioMed", ratio.median(), ".0f"); mac("KAbsRatioLo", ratio.min(), ".0f"); mac("KAbsRatioHi", ratio.max(), ".0f")
mac("KTRatio", (cpu.t_ps.mean() / gpu.t_ps.mean()).median(), ".0f"); mac("KGapRatio", V[V.setting == "VC"].gap.median() / V[V.setting == "VG"].gap.median(), ".1f")
mac("KRelCpuGpu", N[N.setting == "VC"].rel.median() - N[N.setting == "VG"].rel.median(), ".0f")
cl = N[~((N.setting == "LG") & (N.rel > 0))]
for s, g in cl.groupby("setting"):
    mm = g.groupby("model").agg(par=("parameters", "first"), rel=("rel", "median"))
    mac(f"K{s}RhoPar", stats.spearmanr(mm.par, mm.rel).correlation, ".2f")
for tag, df in (("May", N), ("Sep", O)):
    for s in ("VC", "VG"):
        for bs, nm in ((4, "Four"), (16, "Sixteen")):
            x = df[(df.setting == s) & (df.batchsize == bs)]; mac(f"K{tag}{s}Bs{nm}", (x.E_cc.sum() - x.E_m.sum()) / x.E_m.sum() * 100, ".0f")
x = N[N.setting == "LG"]
for t, nm in ((0.0, "Zero"), (0.7, "Seven")): y = x[x.temperature == t]; mac(f"KMayLGT{nm}", (y.E_cc.sum() - y.E_m.sum()) / y.E_m.sum() * 100, ".0f")
for s in ("VC", "VG"):
    p = N[N.setting == s].groupby(["model", "batchsize"]).apply(lambda z: (z.E_cc.sum() - z.E_m.sum()) / z.E_m.sum() * 100, include_groups=False).unstack()
    mac(f"KPair{s}", (p[16.0] - p[4.0]).median(), "+.1f")

# ---------- (C) independent data ----------
arch = ["AlexNet", "VGG16", "ResNet18", "EfficientNet-B3", "Swin-T", "ConvNeXt-T"]                     # Aquino-Britez et al. 2025, Table 7 (kWh, s)
AQ = {"TITAN Xp": dict(ref=[0.1062, 0.1319, 0.1332, 0.1314, 0.1318, 0.1273], cc=[0.0907, 0.1155, 0.1154, 0.1160, 0.1170, 0.1149], tr=[1198, 1197, 1200, 1183, 1201, 1259], tc=[1199, 1197, 1201, 1183, 1201, 1259]),
      "GTX 1080 Ti": dict(ref=[0.1063, 0.1225, 0.1247, 0.1210, 0.1238, 0.1247], cc=[0.0921, 0.1107, 0.1110, 0.1102, 0.1112, 0.1126], tr=[1200, 1191, 1201, 1199, 1206, 1384], tc=[1201, 1192, 1201, 1199, 1206, 1385])}
rows = [(g, a, r * 3.6e6 / t, c * 3.6e6 / tc) for g, d in AQ.items() for a, r, c, t, tc in zip(arch, d["ref"], d["cc"], d["tr"], d["tc"])]
A = pd.DataFrame(rows, columns=["gpu", "arch", "P_m", "P_cc"]); A["gap"] = A.P_m - A.P_cc
b = [stats.theilslopes(A.P_m.values[i], A.P_cc.values[i]) for i in [rng.integers(0, len(A), len(A)) for _ in range(4000)] if len(set(A.P_cc.values[i])) > 2]
mac("KAqGapLo", A.gap.min(), ".0f"); mac("KAqGapHi", A.gap.max(), ".0f"); mac("KAqGapMed", A.gap.median(), ".0f")
mac("KAqPLo", A.P_cc.min(), ".0f"); mac("KAqPHi", A.P_cc.max(), ".0f"); mac("KAqSlope", stats.theilslopes(A.P_m, A.P_cc)[0], ".2f")
mac("KAqSlopeLo", np.percentile([r[0] for r in b], 2.5), ".2f"); mac("KAqSlopeHi", np.percentile([r[0] for r in b], 97.5), ".2f")
BZ = [("Exp 1, 8-GPU node", 38.00, 13.00, 0.3), ("Exp 1, server", 9.375, 2.241, 1.0), ("Exp 1, PC", 4.167, 1.404, 3.0), ("Exp 2, 8-GPU node", 4.80, 2.10, 14.0), ("Exp 2, server", 0.90, 0.83, 35.0), ("Exp 2, PC", 0.45, 0.40, 77.0)]
q = [a / b_ for _, a, b_, _ in BZ]; mac("KBzMlLo", min(q), ".1f"); mac("KBzMlHi", max(q), ".1f"); mac("KBzRho", stats.spearmanr([u for *_, u in BZ], q).correlation, ".2f")

# ---------- (D) base-load gap across studies (descriptive: relative error = gap / wall power by definition) ----------
rows = []
Nc = N[~((N.setting == "LG") & (N.rel > 0))].copy(); Nc["P_m"] = Nc.E_m / Nc.running_time_total_gt; Nc["P_cc"] = Nc.E_cc / Nc.running_time_total
for s, lab in (("VG", "vision, GPU"), ("VC", "vision, CPU"), ("LG", "language, GPU")):
    g = Nc[Nc.setting == s]; rows.append(("Fischer", f"workstation, {lab}", g.P_m.mean(), (g.P_m - g.P_cc).median(), "", g.E_cc.sum() / g.E_m.sum()))
for gpu, d in AQ.items():
    p = pd.DataFrame(d); pm = p.ref * 3.6e6 / p.tr; pc = p.cc * 3.6e6 / p.tc
    rows.append(("Aquino-Britez", f"PC, {gpu}", pm.mean(), (pm - pc).median(), "", p.cc.sum() / p.ref.sum()))
for lab, cc, wm, h in (("8$\\times$V100 node", 1.69, 2.10, 2.0), ("server (LaBRI)", 0.79, 0.83, 73 / 60), ("personal computer", 0.35, 0.40, 109 / 60)):
    rows.append(("Bouza", lab, wm / h * 1000, (wm - cc) / h * 1000, f" $\\pm$ {0.01 / h * 1000:.0f}", cc / wm))
tab = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule", "Study & Machine & Wall [W] & Gap [W] & Tool/meter\\\\", "\\midrule"]
for st, m_, pw, gp, pm_, r_ in rows: tab.append(f"{st} & {m_} & {pw:.0f} & {gp:.0f}{pm_} & {r_:.2f}\\\\")
tab += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "table_gap.tex"), "w").write("\n".join(tab) + "\n")
gaps_single = [r[3] for r in rows if "8$" not in r[1]]
mac("KGapSingleLo", min(gaps_single), ".0f"); mac("KGapSingleHi", max(gaps_single), ".0f"); mac("KGapNode", [r[3] for r in rows if "8$" in r[1]][0], ".0f")

with open(os.path.join(OUT, "macros_context.tex"), "w") as f:
    for k, v in M.items(): f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
print(json.dumps(M, indent=0))
