"""Audit of energy/carbon reporting on the Hugging Face Hub (model cards with a co2_eq_emissions field).
Input: data/hf_co2_eq_emissions_2026-12-13.json (pulled with 01_pull_hf_model_cards.py on 13 Dec 2026)."""
import json, os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "fig")
hf = json.load(open(os.path.join(HERE, "data", "hf_co2_eq_emissions_2026-12-13.json")))
EMPTY = {"", "unknown", "n/a", "na", "none", "not specified", "null", "-", "?", "unspecified"}

def present(d, k):
    v = d.get(k)
    return v is not None and str(v).strip().lower() not in EMPTY

rows = []
for m in hf:
    c = m["co2"]; d = c if isinstance(c, dict) else {"emissions": c}
    tags = [t.lower() for t in (m.get("tags") or [])]
    try: em = float(d.get("emissions"))
    except (TypeError, ValueError): em = np.nan
    try: en = float(d.get("energy_consumed")) if present(d, "energy_consumed") else np.nan
    except (TypeError, ValueError): en = np.nan
    src = str(d.get("source") or "").lower()
    rows.append(dict(
        id=m["id"], author=m["id"].split("/")[0], created=m.get("createdAt"), downloads=m.get("downloads") or 0,
        autotrain=any("autotrain" in t for t in tags) or "autotrain" in m["id"].lower(),
        synthetic=bool(re.search(r"tds-ga|tds-carbon|carbon-card", m["id"], re.I)),
        em=em, kwh=en, structured=isinstance(c, dict),
        f_source=present(d, "source"), f_type=present(d, "training_type"), f_loc=present(d, "geographical_location"),
        f_hw=present(d, "hardware_used"), f_energy=present(d, "energy_consumed"), f_time=present(d, "hours_used") or present(d, "training_time"),
        f_unit=present(d, "unit"), unit=str(d.get("unit") or ""),
        src_cc="codecarbon" in src.replace(" ", ""), src_static=("mlco2" in src.replace(" ", "") or "impact" in src or "estimat" in src) and "codecarbon" not in src.replace(" ", ""),
    ))
df = pd.DataFrame(rows)
df["created"] = pd.to_datetime(df["created"], utc=True, errors="coerce")
df["year"] = df["created"].dt.year
N_all = len(df); N_syn = int(df.synthetic.sum())
df = df[~df.synthetic].copy()
N = len(df); N_auto = int(df.autotrain.sum()); man = df[~df.autotrain].copy(); N_man = len(man)

F = ["f_source", "f_type", "f_hw", "f_loc", "f_time", "f_energy"]
LAB = {"f_source": "Method / tool", "f_type": "Life-cycle stage", "f_hw": "Hardware", "f_loc": "Location / region",
       "f_time": "Duration", "f_energy": "Energy (kWh)"}
cov_all = {f: df[f].mean() * 100 for f in F}
cov_man = {f: man[f].mean() * 100 for f in F}
man["k"] = man[F].sum(axis=1)
only_number = (~df[F].any(axis=1)).mean() * 100
# completeness levels for manual cards
lvl_full = (man.f_energy & man.f_hw & man.f_loc & man.f_time).sum()
lvl_recompute = (man.f_energy & man.f_loc).sum()     # can recompute CO2e with another CI
lvl_energy_hw = (man.f_energy & man.f_hw).sum()
# implied carbon intensity where energy and emissions are both present (HF spec: emissions in grams)
ci = df[(df.kwh > 0) & (df.em > 0)].copy(); ci["ci"] = ci.em / ci.kwh
ci_auth = ci.author.value_counts()
top_auth_share = ci_auth.iloc[0] / len(ci) * 100
# distinct values of CI: share of the single most common rounded value
ci["ci_r"] = ci.ci.round(0)
mode_ci = ci.ci_r.mode().iloc[0]; mode_share = (ci.ci_r == mode_ci).mean() * 100
# match implied CI against CodeCarbon's built-in country intensities (all releases, see 03_codecarbon_version_drift.py)
tab = pd.read_csv(os.path.join(HERE, "codecarbon_ci_by_version.csv"))
def match(v):
    hit = tab[(tab.ci - v).abs() < 0.05]
    return ";".join(sorted(set(hit.iso))) if len(hit) else ""
ci["match_iso"] = ci.ci.map(match)
n_match = int((ci.match_iso != "").sum())
# natural experiment: one author, one workstation, two CodeCarbon data vintages
ne = ci[ci.id.map(lambda i: "3090" in str(next(m for m in hf if m["id"] == i)["co2"].get("hardware_used")))].copy()
ne = ne[ne.author == ci_auth.index[0]]
ne["ci_r"] = ne.ci.round(1)
hours = {m["id"]: m["co2"].get("hours_used") for m in hf if isinstance(m["co2"], dict)}
ne["kwh_h"] = ne.kwh / ne.id.map(lambda i: float(hours.get(i) or np.nan))
vals = ne.ci_r.value_counts()
ci_hi, ci_lo = vals.index[0], vals.index[1]
ne_hi, ne_lo = ne[ne.ci_r == ci_hi], ne[ne.ci_r == ci_lo]
rel_hi = tab[(tab.ci - ci_hi).abs() < 0.05]; rel_lo = tab[(tab.ci - ci_lo).abs() < 0.05]
def vk(v): return tuple(int(x) for x in v.split("."))
first_lo_release = min(rel_lo.released)
late_hi = int((ne_hi.created > pd.Timestamp(first_lo_release, tz="UTC")).sum())
nat = dict(n=len(ne), ci_hi=float(ci_hi), ci_lo=float(ci_lo), n_hi=len(ne_hi), n_lo=len(ne_lo), ratio=float(ci_hi / ci_lo),
           iso=match(ci_hi), versions_hi=sorted(set(rel_hi.version), key=vk), versions_lo=sorted(set(rel_lo.version), key=vk),
           first_lo_release=first_lo_release, late_hi=late_hi, kwhh_hi=float(ne_hi.kwh_h.median()), kwhh_lo=float(ne_lo.kwh_h.median()),
           hi_from=str(ne_hi.created.min().date()), hi_to=str(ne_hi.created.max().date()), lo_from=str(ne_lo.created.min().date()), lo_to=str(ne_lo.created.max().date()),
           loc_reported=int(sum(1 for i in ne.id if present(next(m for m in hf if m["id"] == i)["co2"], "geographical_location"))))
# unit ambiguity
n_unit_kg = int((df.unit.str.lower().str.strip() == "kg").sum())
# magnitude span
nz = df[df.em > 0]
span = np.log10(nz.em.max() / nz.em.min())
n_zero = int((df.em == 0).sum())
# year table
yt = df.groupby("year").agg(n=("id", "size"), auto=("autotrain", "mean"), **{f: (f, "mean") for f in F})
# downloads concentration: share of total downloads among manual cards that carry energy
dl_energy = (man.downloads * man.f_energy).sum() / max(man.downloads.sum(), 1) * 100
# authors concentration among manual cards
auth_man = man.author.value_counts(); top5_share = auth_man.head(5).sum() / N_man * 100; n_auth_man = man.author.nunique()

res = dict(N_all=N_all, N_syn=N_syn, N=N, N_auto=N_auto, N_man=N_man, cov_all=cov_all, cov_man=cov_man, only_number=only_number,
           lvl_full=int(lvl_full), lvl_recompute=int(lvl_recompute), lvl_energy_hw=int(lvl_energy_hw), n_ci=len(ci), ci_median=ci.ci.median(),
           ci_p5=ci.ci.quantile(.05), ci_p95=ci.ci.quantile(.95), ci_top_author=ci_auth.index[0], ci_top_author_share=top_auth_share,
           ci_mode=mode_ci, ci_mode_share=mode_share, ci_n_authors=ci.author.nunique(), n_unit_kg=n_unit_kg, span=span, n_zero=n_zero,
           dl_energy=dl_energy, top5_share=top5_share, n_auth_man=n_auth_man, years=yt.round(3).to_dict(orient="index"),
           n_src_cc=int(df.src_cc.sum()), n_src_static=int(df.src_static.sum()), k_hist=man.k.value_counts().sort_index().to_dict(),
           n_ci_match=n_match, nat=nat)
json.dump(res, open(os.path.join(HERE, "hf_audit.json"), "w"), indent=1, default=float)

def m(name, val, fmt): return "\\newcommand{\\%s}{%s}\n" % (name, format(val, fmt))
with open(os.path.join(OUT, "macros_hf.tex"), "w") as f:
    for nm, v, fm in [("HNall", N_all, ",d"), ("HNsyn", N_syn, "d"), ("HN", N, ",d"), ("HNauto", N_auto, ",d"), ("HNman", N_man, ",d"),
                      ("HOnlyNumber", only_number, ".0f"), ("HFull", lvl_full, "d"), ("HRecompute", lvl_recompute, "d"), ("HEnergyHw", lvl_energy_hw, "d"),
                      ("HNci", len(ci), "d"), ("HCiMed", ci.ci.median(), ".0f"), ("HCiTopShare", top_auth_share, ".0f"), ("HCiMode", mode_ci, ".0f"),
                      ("HCiModeShare", mode_share, ".0f"), ("HCiNauth", ci.author.nunique(), "d"), ("HUnitKg", n_unit_kg, "d"), ("HSpan", span, ".0f"),
                      ("HZero", n_zero, "d"), ("HDlEnergy", dl_energy, ".1f"), ("HTopFive", top5_share, ".0f"), ("HNauthMan", n_auth_man, "d"),
                      ("HSrcCC", int(df.src_cc.sum()), "d"), ("HSrcStatic", int(df.src_static.sum()), "d"),
                      ("HCiMatch", n_match, "d"), ("HManZero", int((man.k == 0).sum()), "d"), ("HManZeroPct", (man.k == 0).mean() * 100, ".0f"),
                      ("NeN", nat["n"], "d"), ("NeHi", nat["ci_hi"], ".1f"), ("NeLo", nat["ci_lo"], ".1f"), ("NeNhi", nat["n_hi"], "d"), ("NeNlo", nat["n_lo"], "d"),
                      ("NeRatio", nat["ratio"], ".2f"), ("NeRatioPct", (nat["ratio"] - 1) * 100, ".0f"), ("NeLate", nat["late_hi"], "d"),
                      ("NeKwhHi", nat["kwhh_hi"], ".2f"), ("NeKwhLo", nat["kwhh_lo"], ".2f"), ("NeLoc", nat["loc_reported"], "d")]:
        f.write(m(nm, v, fm))
    for k, v in cov_man.items(): f.write(m("HMan" + k.split("_")[1].capitalize(), v, ".0f"))
    f.write("\\newcommand{\\NeHiVer}{%s--%s}\n\\newcommand{\\NeLoVer}{%s--%s}\n\\newcommand{\\NeLoFirstRel}{%s}\n" % (nat["versions_hi"][0], nat["versions_hi"][-1], nat["versions_lo"][0], nat["versions_lo"][-1], nat["first_lo_release"]))
    f.write("\\newcommand{\\NeHiFrom}{%s}\n\\newcommand{\\NeHiTo}{%s}\n\\newcommand{\\NeLoFrom}{%s}\n\\newcommand{\\NeLoTo}{%s}\n" % (nat["hi_from"], nat["hi_to"], nat["lo_from"], nat["lo_to"]))
    for k, v in cov_all.items(): f.write(m("HAll" + k.split("_")[1].capitalize(), v, ".0f"))

# ---------- Figure: field coverage (manual vs all) + yearly evolution
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw=dict(width_ratios=[1.05, 1]))
ax = axes[0]
y = np.arange(len(F))
ax.barh(y + 0.2, [cov_all[f] for f in F], height=0.38, color="#b0b7c3", label=f"all cards (n={N:,})")
ax.barh(y - 0.2, [cov_man[f] for f in F], height=0.38, color="#0072B2", label=f"hand-written cards (n={N_man:,})")
ax.set_yticks(y); ax.set_yticklabels([LAB[f] for f in F]); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("Cards reporting the field [%]")
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=1)
ax.set_title("(a) Context reported next to the CO$_2$e figure", fontsize=8.5)
ax = axes[1]
yrs = [y_ for y_ in sorted(yt.index) if yt.loc[y_, "n"] >= 50]
for f, c, mk, ls in [("f_hw", "#0072B2", "o", "-"), ("f_loc", "#E69F00", "s", "--"), ("f_energy", "#009E73", "^", "-."), ("f_time", "#CC79A7", "d", ":")]:
    ax.plot(yrs, [yt.loc[y_, f] * 100 for y_ in yrs], marker=mk, ms=3.5, lw=1.2, ls=ls, color=c, label=LAB[f])
ax2 = ax.twinx(); ax2.bar(yrs, [yt.loc[y_, "auto"] * 100 for y_ in yrs], color="0.85", width=0.5, zorder=0)
ax2.set_ylim(0, 100); ax2.set_ylabel("AutoTrain share [%] (grey bars)", fontsize=7.5, color="0.4"); ax2.tick_params(axis="y", colors="0.4", labelsize=7)
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
ax.set_xticks(yrs); ax.set_ylim(0, 100); ax.set_ylabel("Cards reporting the field [%]")
ax.legend(frameon=False, fontsize=6.8, loc="upper left")
ax.set_title("(b) Evolution by creation year", fontsize=8.5)
for a_ in [axes[0], ax]:
    a_.spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(OUT, "hf_audit.pdf"), bbox_inches="tight")
print(json.dumps({k: v for k, v in res.items() if k != "years"}, indent=1, default=float))
print(ci.match_iso.value_counts().head(10))
print(yt.round(3).to_string())
