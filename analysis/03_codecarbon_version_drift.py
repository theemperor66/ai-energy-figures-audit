"""Version drift of CodeCarbon's built-in default factors (grid carbon intensity, RAM model).
Downloads each CodeCarbon wheel from PyPI (cached in data/codecarbon_wheels) and extracts
the national carbon intensities in data/private_infra/global_energy_mix.json."""
import json, os, subprocess, glob, zipfile, io, urllib.request
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "fig")
CACHE = os.path.join(HERE, "data", "codecarbon_wheels"); os.makedirs(CACHE, exist_ok=True)
meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/codecarbon/json", timeout=60))
rel = {v: files for v, files in meta["releases"].items() if files and not any(c in v for c in "abrc")}
def vkey(v): return tuple(int(x) for x in v.split("."))
LAST_RELEASE = (3, 3, 3)   # newest release when the paper was written (14 Dec 2026); later releases are ignored so that the numbers stay reproducible
versions = sorted([v for v in rel if (2, 0, 0) <= vkey(v) <= LAST_RELEASE], key=vkey)
rows = []
for v in versions:
    whl = [f for f in rel[v] if f["filename"].endswith(".whl")]
    if not whl: continue
    path = os.path.join(CACHE, whl[0]["filename"])
    if not os.path.exists(path):
        urllib.request.urlretrieve(whl[0]["url"], path)
    z = zipfile.ZipFile(path)
    name = [n for n in z.namelist() if n.endswith("private_infra/global_energy_mix.json")]
    if not name: continue
    mix = json.load(z.open(name[0]))
    for iso in list(mix.keys()):
        x = mix.get(iso)
        if isinstance(x, dict) and "carbon_intensity" in x:
            rows.append(dict(version=v, released=whl[0]["upload_time"][:10], iso=iso, ci=x["carbon_intensity"], data_year=x.get("year")))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "codecarbon_ci_by_version.csv"), index=False)
df = df.copy()
piv = df.pivot_table(index=["version", "released"], columns="iso", values="ci").reset_index()
piv["vk"] = piv.version.map(vkey); piv = piv.sort_values("vk")
# changes: for each country, list of distinct values with first version
chg = {}
for iso in ["DEU", "NLD", "FRA", "USA"]:
    s = df[df.iso == iso].sort_values("version", key=lambda c: c.map(vkey))
    s = s[s.ci.round(3).ne(s.ci.round(3).shift())]
    chg[iso] = s[["version", "released", "ci", "data_year"]].to_dict(orient="records")
span = {iso: (df[df.iso == iso].ci.max() / df[df.iso == iso].ci.min()) for iso in ["DEU", "NLD", "FRA", "USA"]}
json.dump(dict(changes=chg, span=span, n_versions=int(piv.shape[0]), first=piv.version.iloc[0], last=piv.version.iloc[-1]),
          open(os.path.join(HERE, "codecarbon_drift.json"), "w"), indent=1, default=float)
def m(name, val, fmt): return "\\newcommand{\\%s}{%s}\n" % (name, format(val, fmt))
with open(os.path.join(OUT, "macros_drift.tex"), "w") as f:
    f.write(m("DNver", piv.shape[0], "d")); f.write("\\newcommand{\\DFirst}{%s}\n\\newcommand{\\DLast}{%s}\n" % (piv.version.iloc[0], piv.version.iloc[-1]))
    for iso in ["DEU", "NLD", "FRA", "USA"]:
        s = df[df.iso == iso]
        f.write(m("D%sMin" % iso, s.ci.min(), ".0f")); f.write(m("D%sMax" % iso, s.ci.max(), ".0f")); f.write(m("D%sSpan" % iso, (s.ci.max() / s.ci.min() - 1) * 100, ".0f"))
# figure
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.3, 2.3))
x = np.arange(len(piv))
for iso, c, mk, ls in [("DEU", "#0072B2", "o", "-"), ("NLD", "#E69F00", "s", "--"), ("USA", "#009E73", "^", "-."), ("FRA", "#CC79A7", "d", ":")]:
    ax.step(np.append(x, len(piv)), np.append(piv[iso].values, piv[iso].values[-1]), where="post", color=c, ls=ls, lw=1.4, label={"DEU": "Germany", "NLD": "Netherlands", "USA": "USA", "FRA": "France"}[iso])
ax.axhline(475, color="0.4", ls=":", lw=0.9); ax.text(len(piv) - 1, 482, "default if country unknown: 475", ha="right", fontsize=7, color="0.35")
step = max(1, len(piv) // 9)
ax.set_xticks(x[::step]); ax.set_xticklabels([f"{v}\n{d[:7]}" for v, d in zip(piv.version.iloc[::step], piv.released.iloc[::step])], fontsize=6.6)
ax.set_ylabel("Built-in grid intensity\n[gCO$_2$e/kWh]"); ax.set_xlabel("CodeCarbon release (version, release month)")
ax.set_ylim(0, 520); ax.legend(frameon=False, ncol=4, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "codecarbon_drift.pdf"), bbox_inches="tight")
print(json.dumps(chg, indent=1)); print(span, piv.shape[0], piv.version.iloc[0], piv.version.iloc[-1])
