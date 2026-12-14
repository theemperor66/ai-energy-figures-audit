"""Cross-study synthesis: ratio of software-reported to externally measured energy in eight validation studies.
Values are transcribed from the cited papers (tables/text); see the 'where' column for the exact location."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "src", "fig")
FJ = json.load(open(os.path.join(HERE, "fischer_reanalysis.json"))); FIS = FJ["res"]
# ratio = tool / meter (1.0 = perfect agreement); lo/hi = range reported
rows = [
 # study, tool (mode), setting, lo, hi, where
 ("Fischer 2025 [start paper]", "CodeCarbon 3 (machine)", "Workstation, 1 GPU, inference", FJ["ratio_lo"], FJ["ratio_hi"], "re-analysis of public data, all runs that underestimate"),
 ("Aquino-Britez 2025", "CodeCarbon 2.4.1", "PC, 1 GPU, training (2 GPUs)", 0.854, 0.911, "Table 7 (own ratios)"),
 ("Aquino-Britez 2025", "CarbonTracker 1.2.5 (PUE removed)", "PC, 1 GPU, training (2 GPUs)", round(1.147 / 1.55, 3), round(1.198 / 1.55, 3), "Table 7 (own ratios), divided by the PUE of 1.55 that CarbonTracker 1.2.5 multiplies in (Aquino Fig. 5; constants.py); as reported 1.147-1.198"),
 ("Bouza 2023", "CodeCarbon (machine)", "8xV100 node / server / PC, training", 0.80, 1.02, "Table 13"),
 ("Bouza 2023", "CodeCarbon (process)", "8xV100 node, training", 0.66, 0.68, "Table 10/11 (own ratios)"),
 ("Bouza 2023", "CarbonTracker (no PUE)", "8xV100 node / server / PC, training", 0.64, 0.90, "Table 13 (caption: without considering PUE)"),
 ("Bouza 2023", "eco2AI (machine)", "8xV100 node / server / PC, training", 0.50, 0.87, "Table 13"),
 ("Xu 2023", "CodeCarbon (total)", "8xV100 node, training", 0.54, 0.58, "Table 7 (own ratios)"),
 ("Cao 2020", "experiment-impact-tracker", "2 desktop PCs, inference", 0.53, 1.47, "Sec. 3.1: |error| 2-47 %"),
]
df = pd.DataFrame(rows, columns=["study", "tool", "setting", "lo", "hi", "where"])
df.to_csv(os.path.join(HERE, "cross_study_ratios.csv"), index=False)
plt.rcParams.update({"font.family": "serif", "font.size": 8.3, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.3, 2.9))
y = np.arange(len(df))[::-1]
colors = {"CodeCarbon": "#0072B2", "CarbonTracker": "#E69F00", "eco2AI": "#CC79A7", "experiment": "#7f7f7f"}
for yi, (_, r) in zip(y, df.iterrows()):
    c = next(v for k, v in colors.items() if r.tool.startswith(k))
    if r.study.startswith("Cao"):
        ax.plot([r.lo, r.hi], [yi, yi], color=c, lw=4, alpha=.25, solid_capstyle="butt")
        ax.text(r.hi + 0.02, yi, "sign not reported", va="center", fontsize=6.5, color="0.35")
    else:
        ax.plot([r.lo, r.hi], [yi, yi], color=c, lw=4, alpha=.85, solid_capstyle="butt")
ax.axvline(1.0, color="0.3", ls="--", lw=0.8)
ax.set_yticks(y); ax.set_yticklabels([f"{s}: {t}" for s, t in zip(df.study, df.tool)], fontsize=7.2)
ax.set_xlabel("Energy reported by the tool / energy measured externally")
ax.set_xlim(0.45, 1.7)
ax.text(1.005, y[0] + 0.55, "tool = meter", fontsize=6.8, color="0.3")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cross_study.pdf"), bbox_inches="tight")
print(df.round(3).to_string())
