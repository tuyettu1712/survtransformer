# Dynamic Prediction of Full Vaccination Schedules: A Candidate-Query Survival Transformer versus a Discrete-Time Hazard Model

Tuyet Tu (tu.tu@northeastern.edu), Khoury College of Computer Sciences, Northeastern University
Supervised by Professor Predrag Radivojac

This repository predicts when customers of a private vaccination provider come back and which doses they take, then
adds the predictions up to weekly demand. Two models are compared: a discrete-time hazard model and CQ-SurvFormer, a
survival transformer that gets one query for each candidate disease, with a GRU encoder as a second variant. Two
simple baselines (top-down and bottom-up) serve as references.

## Dataset

The real data of the provider is private and is not included. This repository runs on a synthetic dataset instead:
`data/synthetic/` holds tables with exactly the columns of the real tables (`code/src/schedpred/schema.py`), made by
the seeded generator `code/src/schedpred/synth.py` (seed 6140, 2,865 customers). Every name in it (vaccines, centers,
provinces, regions) is made up, and it contains no real customer. `data/synthetic/processed/` holds the cleaned tables
and model inputs built from it.

Two ways to get the data:

- (A) Regenerate it with the generator (the same seed gives the same tables), from `code/`:

  ```bash
  uv run python -m schedpred.synth --out ../data/synthetic \
      --origin 2025-10-31 --train-start 2023-11-01 --data-end 2026-10-31
  uv run python -m schedpred.checks ../data/synthetic      # data quality report
  ```

- (B) Use the tables already in `data/synthetic/`. Nothing to do.

Every number in this repository comes from the synthetic data. It checks that the code runs end to end and says
nothing about the models on the real data.

## Code version behind the outputs

The notebook outputs in `code/notebooks/` were produced by the code of this commit, from the run folders that
`code/scripts/pipeline_synthetic_run.py` wrote on 2026-12-14.

## Notebooks

The notebooks in `code/notebooks/` are the analysis of the results, saved with their outputs on the synthetic data.
They read only the run folders of the pipeline in `experiments/results/` and the tables in `data/synthetic/`, through
the helpers of `code/notebooks/nb_utils.py` (`FINAL_RUNS` lists the folders). Each states its question, inputs and
method, and saves its figures in `code/notebooks/figures/<notebook>/`. A part whose run the synthetic pipeline does
not make (other alpha levels, seeds 2 and 3, the scheduled sampling mode, the hazard runs with and without class
weights) prints "not produced by the synthetic pipeline" and the notebook goes on.

| Notebook | Question |
|---|---|
| 00_data_overview.ipynb | How many customers, doses, regimens, diseases and vaccines are in the sample, which dates do they cover, and how many customers have a waiting spell in the training, validation and test parts? |
| 01_sample_and_cohorts.ipynb | Who is in the sample (age group, customer type, region, cohort), do the sample weights change these shares, and how do weekly doses move around Tet? |
| 02_spells_and_candidates.ipynb | How many waiting spells end with a visit, how long are they, how many candidate diseases does each carry, and how many given diseases are among the candidates? |
| 03_dose_thresholds.ipynb | How were the dose thresholds chosen on the held-out customers, and how does the micro F1 change with the threshold? |
| 04_main_results.ipynb | How well does each model predict when a customer returns for the next visit and which doses are given at it? |
| 05_horizon_and_chain.ipynb | How many months ahead do the predictions stay reliable, and how does the error grow along a chain of predicted visits? |
| 06_subgroups.ipynb | Do the predictions hold up across age groups, customer types, visit-history groups, vaccine groups and diseases? |
| 07_demand_forecast.ipynb | How close is the forecast of weekly doses per disease to the doses given, at 3, 6, 9 and 12 months? |
| 08_calibration.ipynb | Do the dose probabilities and the visit-timing probabilities agree with what happened? |
| 09_training_ablations.ipynb | How did the validation losses evolve, which epoch was kept, and how long did training take? |
| 10_error_analysis.ipynb | Which customers get no predicted visit day, where are the day errors largest, and which diseases are predicted badly? |

## Not included

- The real data of the provider, and every result computed on it.
- The trained model checkpoints of the real runs.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything runs on the CPU. From `code/`:

```bash
uv sync
uv run pytest            # the tests (about 10 minutes)
```

`uv sync` installs the locked packages (PyTorch, pandas, scikit-learn, statsmodels and others). Tests that need the
real data are skipped.

## Folder layout

```
survtransformer/
  code/                       the Python package schedpred, its scripts, tests and notebooks (see code/README.md)
  code/notebooks/             the eleven result notebooks, saved with their outputs, and their figures
  data/synthetic/             the synthetic tables (read only)
  data/synthetic/processed/   the cleaned tables and model inputs built from them
  experiments/results/        one folder per run, written by the scripts, never overwritten
  archive/                    files moved aside by the scripts instead of being overwritten
```

`experiments/` and `archive/` are created next to `code/` when needed and are not part of the repository.

## Reproduce

Steps run from `code/`.

1. Get the data, (A) or (B) above.
2. Run the whole flow: `uv run python scripts/pipeline_synthetic_run.py` (`--regenerate` does (A) first). It calls
   the existing scripts in order: the model inputs (`preprocess_inputs_run.py`), the top-down and bottom-up
   baselines (`baseline_run.py`), the hazard model (`hazard_train.py`), the inputs of CQ-SurvFormer
   (`survformer_shards.py`), a short training of CQ-SurvFormer with the transformer encoder and with the GRU encoder
   (`survformer_train.py`, `survformer_join.py`), and the evaluation (`evaluation_run.py`): the metrics of the next
   visit and its doses, the chained visits 1 to 3, and the Monte Carlo weekly demand with its WAPE (weighted absolute
   percentage error) at 3, 6, 9 and 12 months. The time and peak memory of every step are written to
   `experiments/results/<date>_synthetic_pipeline/steps.csv`. On a laptop CPU the run takes about 70 minutes, and
   each step stays under 2.5 GB of memory.
3. Rerun the notebooks: set `RUN_DATE` in `code/notebooks/nb_utils.py` to the date in the new folder names, then
   `cd notebooks && uv run jupyter execute --inplace *.ipynb`.

The baseline script names its folders by the date and never overwrites them, so the pipeline runs once a day unless
the folders `experiments/results/<date>_synthetic_top_down` and `..._bottom_up` are moved away first.

## Limits of reproduction

- The pipeline trains CQ-SurvFormer only briefly (2 epochs of 30 steps, small size) and uses fewer bootstrap
  resamples and Monte Carlo runs than the real runs, so that it runs on a laptop.
- Training with a fixed seed may still give small differences across machines and library versions.

## Code layout

`code/src/schedpred/`, one module per name prefix:

- `config.py`: fixed dates and settings. `schema.py`: the columns of every table. `io.py`: loaders of the data files.
  `groups.py`: age group, cohort and customer type labels. `geography.py`: provinces and regions. `prices.py`: price
  helpers.
- `synth.py`: the seeded synthetic data. `checks.py`: the data quality report.
- `preprocess.py`, `preprocess_regimen.py`, `preprocess_prices.py`: cleaning of the tables.
  `preprocess_inputs.py`: the shared model inputs (visits, waiting spells, candidates). `preprocess_baseline.py`:
  inputs of the baselines.
- `due_dates.py`, `due_dates_products.py`, `due_dates_numeric.py`: candidate doses, due dates, and the step that
  combines diseases into doses.
- `baseline.py`: the top-down and bottom-up baselines.
- `hazard.py`, `hazard_inputs.py`: the two-part discrete-time hazard model and its inputs.
- `survformer.py`, `survformer_sequence.py`, `survformer_data.py`, `survformer_training.py`, `survformer_sampling.py`:
  CQ-SurvFormer, its inputs, training with scheduled sampling, and prediction.
- `evaluation.py`, `evaluation_metrics.py`, `evaluation_truth.py`, `evaluation_chain.py`, `evaluation_bootstrap.py`,
  `evaluation_synth.py`: the shared evaluation, the truth, chains of predicted visits and Monte Carlo weekly demand.

Other folders of `code/`:

- `scripts/`: command line entry points for the steps above.
- `notebooks/`: the eleven result notebooks and their helpers (`nb_utils.py`).
- `tests/`: tests with small synthetic data. Run with `uv run pytest`.

## Author

Tuyet Tu - tu.tu@northeastern.edu
