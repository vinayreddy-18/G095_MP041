# G095_MP041
MLOps Mini Project – Auto-Rickshaw Fare Prediction (Indore) | SCSE3040 | Group G095

## Stage 4 — Monitoring, Retraining & Holdout Prediction

Run from the repository root in order:

```bash
python -m src.rebuild_v1      # only if mlruns/ is missing
python -m src.drift
python -m src.evaluate_later
python -m src.retrain
python -m src.promote
python -m src.predict_holdout
python -m src.fill_findings
```
