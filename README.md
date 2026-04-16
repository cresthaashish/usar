# Dual-XAI Swarm Prototype — v2 (Updated)

This updated version adds:
- velocity features (vx, vy) and sensor noise,
- evaluation metrics and logging (`runs/logs/metrics.csv`),
- dashboard plots (reward, success rate, coverage),
- simple explanation fidelity checks.

## Install
```bash
pip install -r requirements.txt
```

## Train (creates checkpoints + metrics)
```bash
python -m src.mappo_train
```

Outputs:
- `runs/checkpoints/final.pt`
- `runs/logs/metrics.csv`

## Dashboard
```bash
streamlit run src/dashboard_app.py
```

Note: because observation size changed, you must retrain once to generate a new `final.pt`.
# usar
