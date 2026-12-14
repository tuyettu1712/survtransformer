# schedule_prediction

Predict when customers of a private vaccination provider return and which doses they take, then
aggregate to weekly demand per vaccine product. The project documents are kept on the owner's computer, not in git.

```bash
uv sync                                   # create .venv and install
uv run pytest                             # run tests
uv run python -m schedpred.synth --out ../data/synthetic \
    --origin 2025-10-31 --train-start 2023-11-01 --data-end 2026-10-31   # regenerate the synthetic tables (seeded)
uv run python -m schedpred.checks ../data/synthetic        # data quality report
uv run python scripts/pipeline_synthetic_run.py            # the whole flow on the synthetic tables (CPU, about 70 minutes)
```

`scripts/pipeline_synthetic_run.py` calls the existing scripts in order: model inputs, the top-down and bottom-up
baselines, the hazard model, CQ-SurvFormer with the transformer and the GRU encoder (a short training), and the
evaluation (metrics, chained steps and Monte Carlo weekly demand). Add `--regenerate` to rebuild the synthetic tables
first. The run folders go to `../experiments/results/`; the baseline script names its folders by the date, so the
pipeline runs once a day unless those folders are moved away.

Data files live in `../data/`, outside this repository, and are never committed. This includes the
synthetic tables: only their seeded generator (`src/schedpred/synth.py`) is committed, and the command
above rebuilds the same tables. Reports that show numbers and notebooks saved with outputs are never
committed either.
