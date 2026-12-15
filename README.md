# survtransformer

Status: this first commit holds only this README. The code and the synthetic data follow in the next commit.

Predict when customers of a private vaccination provider come back and which doses they take, then add the
predictions up to weekly demand. Two models are compared: a discrete-time hazard model and CQ-SurvFormer, a
survival transformer that gets one query for each candidate disease, with a GRU encoder as a second variant.
Two simple baselines (top-down and bottom-up) serve as references.

This repository holds the code and a small synthetic dataset. Every name in that dataset (vaccines, centers,
provinces, regions) is made up, and it contains no real customer. The real data is not included.

## Layout

```
code/                 the Python package schedpred, its scripts and tests (see code/README.md)
data/synthetic/       the synthetic tables, made by code/src/schedpred/synth.py (seed 6140)
data/synthetic/processed/   the cleaned tables and model inputs built from them
```

The scripts write their run folders to `experiments/results/` and move replaced files to `archive/`. Both folders
are created next to `code/` when needed.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/) are needed. Everything runs on the CPU.

```bash
cd code
uv sync
uv run pytest            # the tests (about 10 minutes)
```

## Run the whole flow on the synthetic data

Choose one of the two ways to get the data, then run the pipeline.

(A) Regenerate the synthetic tables with the seeded generator (the same seed gives the same tables):

```bash
cd code
uv run python -m schedpred.synth --out ../data/synthetic \
    --origin 2025-10-31 --train-start 2023-11-01 --data-end 2026-10-31
uv run python -m schedpred.checks ../data/synthetic      # data quality report
```

(B) Use the synthetic tables already in `data/synthetic/`. Nothing to do.

Then run the pipeline:

```bash
cd code
uv run python scripts/pipeline_synthetic_run.py
```

It calls the existing scripts in order: the model inputs, the top-down and bottom-up baselines, the hazard model,
CQ-SurvFormer with the transformer encoder and with the GRU encoder (a short training), and the evaluation: the
metrics of the next visit and its doses, the chained visits 1 to 3, and the Monte Carlo weekly demand with its WAPE
(weighted absolute percentage error) at 3, 6, 9 and 12 months. `--regenerate` rebuilds the synthetic tables
first, so it does (A) in the same command. The time and peak memory of every step are written to
`experiments/results/<date>_synthetic_pipeline/steps.csv`. On a laptop CPU the run takes about 70 minutes, most of it in the
chained steps and Monte Carlo runs of the three models, and each step stays under 2.5 GB of memory.

The baseline script names its folders by the date and never overwrites them, so the pipeline runs once a day unless
the folders `experiments/results/<date>_synthetic_top_down` and `..._bottom_up` are moved away first.

The numbers on synthetic data check that the code runs end to end; they say nothing about the models on real data.
