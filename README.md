# Data and code for "How Reliable Are Published Energy and Carbon Figures for AI?"

Analysis code, the collected Hugging Face data and the generated numbers, tables and figures of a seminar paper
(University of Regensburg, Chair of Programming and Software Engineering, seminar *Software Engineering in Research and Practice*, 2026).
The paper re-analyses the public results of R. Fischer, *Ground-truthing AI energy consumption* (CodeCarbon against external meters),
audits Hugging Face model cards that report CO2e, and measures how CodeCarbon's built-in grid intensities change between releases.

## What is in this repository

| Path | Content |
|---|---|
| `analysis/00_fetch_data.py` | downloads the start paper's per-run results from its own repository at a fixed commit and checks SHA-256 checksums |
| `analysis/01_pull_hf_model_cards.py` | collection: all Hub models with a `co2_eq_emissions` entry (public API, no login) |
| `analysis/02_reanalyse_fischer.py` | affine fit of wall power against CodeCarbon power |
| `analysis/03_codecarbon_version_drift.py` | downloads CodeCarbon 2.0.0 to 3.3.3 from PyPI and extracts the built-in grid intensities |
| `analysis/04_audit_hf_model_cards.py` | field coverage of the model cards, implied carbon intensities, match with the CodeCarbon releases |
| `analysis/05_cross_study_synthesis.py` | ratios transcribed from eight validation studies (with table or section) |
| `analysis/06_robustness.py` | cluster bootstrap, out-of-sample calibration, ranking resolution, all-country drift |
| `analysis/07_start_paper_context.py` | two campaigns of the start paper, absolute error = power gap x runtime, base-load gaps |
| `analysis/data/hf_co2_eq_emissions_2026-12-13.json` | **the collected Hugging Face data** (see `analysis/data/README.md`) |
| `src/fig/` | the numbers (`macros_*.tex`), tables and figures that the paper includes, as produced by the scripts |

## Data

* **Included:** the Hugging Face snapshot of 13 December 2026 (3,136 records: id, dates, downloads, likes, tags and the card's `co2_eq_emissions` value; no card text).
  It is public metadata of public repositories and keeps the rights of its authors, so the MIT licence below does not cover it. Details: `analysis/data/README.md`.
* **Not included, fetched by the scripts:** the start paper's CSV files (its repository has a copyright notice but no open licence)
  and the CodeCarbon wheels (MIT, from PyPI).
* **Values from the literature** (Aquino-Britez et al. 2025, Bouza et al. 2023, Xu et al. 2023, Cao et al. 2020) are typed into scripts 05 and 07 with their source table.

## Reproduce

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # numbers in the paper: Python 3.13
cd analysis
for s in 00_fetch_data 02_reanalyse_fischer 03_codecarbon_version_drift 04_audit_hf_model_cards \
         05_cross_study_synthesis 06_robustness 07_start_paper_context; do python3 $s.py; done
```

The scripts need internet access for 00 (GitHub), 03 (PyPI, about 20 MB) and, if the cache is empty, 07. A full run takes a few minutes. They write to
`analysis/*.json|csv` (intermediate) and to `src/fig/` and are deterministic (fixed seeds): the text outputs (`macros_*.tex`, `table_*.tex`) are
byte-identical to the ones in this repository. The PDF figures carry a creation timestamp, so they are not byte-identical, but their text content is.
Script 03 stops at CodeCarbon 3.3.3, the newest release when the paper was written, so later releases do not change the results.
Script 01 writes a new dated snapshot and is optional, because scripts 04 and 06 read the 2026-12-13 file.

## Limits

One workstation and one tracker version (start paper), one platform on one day (Hugging Face). The paper discusses these and other limits in its Discussion chapter.

## Licence

Code: MIT (`LICENSE`). The data file under `analysis/data/` is not covered by it, see "Data" above.
