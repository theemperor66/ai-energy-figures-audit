# Data

## `hf_co2_eq_emissions_2026-12-13.json` (included)

Metadata of all models on the Hugging Face Hub whose model card has a `co2_eq_emissions` entry, retrieved on 13 December 2026
with `analysis/01_pull_hf_model_cards.py` from the public Hub API (`https://huggingface.co/api/models?filter=co2_eq_emissions&full=true&cardData=true`, no login).

* 3,136 records, JSON list, SHA-256 `65800791d845935ff76656d5fb3d4165d3c1cb0e3ba1c940ab19854f56d14322`
* Fields per record: `id` (`owner/model`), `createdAt`, `lastModified`, `downloads`, `likes` (the last two as of the retrieval date), `pipeline_tag`, `library_name`, `tags`,
  and `co2`, the value of the card's `co2_eq_emissions` entry exactly as written by the author (a number, or an object with keys such as `emissions`, `source`,
  `training_type`, `geographical_location`, `hardware_used`, `on_cloud`, `cpu_model`, `ram_total_size`).
* Not included: the text of the model cards, any file of the models, any e-mail address.
* The model ids contain the public account names of the authors. If you are an account owner and want an entry removed, please open an issue.
* The records describe other people's repositories. Their rights remain with the model authors and Hugging Face (see the Hub's terms of service).
  The MIT licence of this repository does not apply to this file.

## Not included, fetched by the scripts

| Data | Source | Fetched by |
|---|---|---|
| Per-run results of the start paper, May 2026 (6 CSV files) and logs of September 2025 (12 files) | https://github.com/raphischer/ai-energy-validation, commit `e9bb6bc112096e960ad3516925645c64faccdedf`. The repository has a copyright notice but no open licence, so the files are not copied here. | `analysis/00_fetch_data.py` (checks SHA-256) and `analysis/07_start_paper_context.py` |
| CodeCarbon releases 2.0.0 to 3.3.3 (MIT licence) | https://pypi.org/project/codecarbon/ | `analysis/03_codecarbon_version_drift.py` |

Values transcribed from the tables of other studies (Aquino-Britez et al. 2025, Bouza et al. 2023, Xu et al. 2023, Cao et al. 2020) are typed into
`analysis/05_cross_study_synthesis.py` and `analysis/07_start_paper_context.py` with the table or section they come from.
