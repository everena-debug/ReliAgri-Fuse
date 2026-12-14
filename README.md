# ReliAgri-Fuse

Code, configurations, split manifests and unrounded outputs for the manuscript
*"ReliAgri-Fuse: An Explainable EfficientNetV2-S, TabNet and LSTM Autoencoder Framework with
Reliability-Aware Adaptive Fusion for Integrated Cotton Disease and Crop Health Assessment"*
(International Journal of Intelligent Engineering and Systems, manuscript 20267793).

Every fusion, Crop Health Index (CHI) and robustness table of the paper (Tables 16-29) is regenerated on a
CPU in a few minutes from the files in `outputs/`. Retraining the branch models needs a GPU (Kaggle T4).

## Repository layout

| Path | Content |
|---|---|
| `src/reliagri_core.py` | calibration, metrics, split-conformal reliability, duplicate audit, splits, climate windowing, fusion operators, CHI (NumPy / scikit-learn only) |
| `src/reliagri_benchmark.py` | paired-scenario benchmark of the first revision (Tables 16-21, Figs. 9-11) |
| `scripts/revision2_tables.py` | all second-revision analyses: explicit thresholds, fair baselines, hierarchical bootstrap, dependence and prevalence shift, joint action/deferral cost, CHI checks |
| `notebooks/ReliAgri_Fuse_main.ipynb` | full training and evaluation pipeline (GPU, about 95 min on a T4) |
| `notebooks/ReliAgri_external_evaluation.ipynb` | inference-only external image evaluation (CPU) |
| `notebooks/ReliAgri_revision2_experiments.ipynb` | weather type labels and shifts (CPU) and the image comparison models of Section 4.12 (GPU, about 25 min) |
| `outputs/config.json`, `outputs/environment.json` | every hyper-parameter, seed, threshold, package version and dataset MD5 |
| `outputs/splits/` | image split with duplicate group of every image, duplicate pairs (edges) and groups, five repeated image splits, soil split and scaler, climate window list with input and label dates and split labels, climate scaler |
| `outputs/pools/` | unrounded calibrated branch outputs (validation / test, clean and corrupted): `p`, `p_raw`, `conf`, `cert`, `pval`, `y`, `id` |
| `outputs/fusion_v2/` | scenario indices (`scenario_indices_{val,test}.csv`), fusion tables, stress tests, CHI per scenario, Shapley attributions, representative cases, alpha selection |
| `outputs/RESULTS_SUMMARY.json` | branch-level metrics of the original reproducibility run; its `fusion` section (alpha = 0.01) is from the first revision and is superseded by `outputs/fusion_v2/` and `outputs/revision2/` (alpha = 0.005) |
| `outputs/revision2/` | outputs of `scripts/revision2_tables.py` |
| `outputs/revision2_kaggle/` | outputs of the revision-2 notebook (weather per-type labels, shift conditions, image comparison models) |
| `outputs/metrics/` | branch-level tables (image, soil, climate), training histories, Grad-CAM plausibility |

Model checkpoints (three EfficientNetV2-S members, three TabNet members, the climate autoencoder and the stress
LSTM; about 255 MB) are attached to the GitHub release `v2.0` as `checkpoints.zip`.

## Reproduce the tables

```bash
pip install -r requirements.txt
# first-revision benchmark (Tables 16-21, Figs. 9-11)
python src/reliagri_benchmark.py --pools outputs/pools --out outputs/fusion_rerun
# second-revision analyses (thresholds, fair baselines, bootstrap, shifts, CHI)
python scripts/revision2_tables.py --pools outputs/pools --splits outputs/splits \
       --kaggle outputs/revision2_kaggle --out outputs/revision2
```

Fixed settings (also in `outputs/config.json`): seeds 42-44 (ensemble members), 142-146 (repeated splits),
benchmark seed 42 (validation scenarios) and 43 (test scenarios), 20,000 scenarios per split, image and soil
adverse prevalence 0.5 and natural climate prevalence, gate level alpha = 0.005 selected on validation scenarios,
priors 0.502 / 0.495 / 0.422 (image / soil / climate), action threshold 1/6 for a 5:1 cost ratio, CHI cut-offs
74 and 41, image binary temperature 0.5665 (clean + blurred validation images), 1,000 scenario bootstrap
resamples and 300 hierarchical (source-level) resamples.

## Dataset preparation

The datasets are public and are **not** redistributed here; files are referenced by relative path or row index.

1. Cotton Leaf Disease Dataset (Kaggle `seroshkarim/cotton-leaf-disease-dataset`), folder `cotton/`
   with `bacterial_blight`, `curl_virus`, `fussarium_wilt`, `healthy`.
2. Crop Recommendation Dataset (Kaggle `atharvaingle/crop-recommendation-dataset`), `Crop_recommendation.csv`
   (MD5 5e743dd4cf49f84d23a904cd51c9b5b8).
3. World / Global Weather Repository (Kaggle `nelgiriyewithana/global-weather-repository`),
   `GlobalWeatherRepository.csv`. The file is updated daily; the notebooks keep records up to 2026-10-13
   (170,928 records; MD5 of the snapshot used: 52b6f18bd2de5ed304112c839f6881f5).
4. External test set: Cotton Leaf Disease Dataset with Severity Levels (Mendeley Data, DOI 10.17632/74jsdxtmx2.3),
   original images only; images within Hamming distance 6 (dHash) of any training-collection image are removed.

Label map (folder name to class): `bacterial_blight` / names containing "blight"; `curl_virus` / "curl";
`fussarium_wilt` / "wilt" or "fusar"; `healthy` / "healthy" or "fresh"; folders of other diseases are skipped.
Weather: one record per location-day (mean; precipitation = maximum of the snapshots of that day),
7 input days + 3 label days, heat >= 35 C, chilling <= 12 C, heavy rain >= 10 mm; partitions by unseen
location and later period with a 7-day gap applied to the full 10-day support.

## Citation and licence

Please cite the article above. Add a licence file of your choice before making the repository public.
