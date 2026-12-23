# svr-optics

Code for the paper **"High-Efficiency Confinement Loss Prediction via Support Vector Regression"** (IEEE SIU 2026), by M. K. Hmoud, A. Yasli and C. Kalyoncu.

Designing a photonic crystal fiber sensor normally takes slow physics simulations. This project trains a model to predict a design's confinement loss from its geometry instead, using 432 simulated samples from 9 designs.

## Results

Mean squared error on log-scaled loss (lower is better):

| Model | Unseen design | 9-fold average |
|---|---|---|
| Baseline neural network (Zelaci et al. 2021) | 0.894 | |
| GAN-augmented neural network (Zelaci et al. 2021) | 0.314 | 0.825 |
| Machine-learning-enhanced ANN (Ehyaee et al.) | 0.084 | |
| **Optimized SVR (this work)** | **0.121** | **0.246** |

The first column follows the earlier paper's method, with one design held out for testing. The second repeats the test with each of the 9 designs held out in turn, which is a stricter check.

- **Synthetic data made the kernel models worse.** Adding GAN samples raised the SVR's error from 0.121 to 0.197.
- **The outer cladding geometry matters most**, according to SHAP analysis.
- **Pitch is the most sensitive dimension:** 3% manufacturing noise in it makes the resonance peak vary by 1.23 nm (standard deviation).

![Feature importance from SHAP analysis](feature_importance_bar.png)

## Layout

| Path | What it is |
|---|---|
| `src/data.py` | Loading, scaling and grouping samples by design |
| `src/models/` | SVR baselines and the neural networks (TensorFlow) |
| `src/wgan.py`, `src/wgan_paper.py` | GAN data augmentation (PyTorch) |
| `src/evaluate_*.py` | Comparisons between models |
| `src/robustness.py` | Monte Carlo test of manufacturing tolerance |
| `results_*.csv` | Saved results |

## Run

Use a Python version that TensorFlow supports. Run everything from the project root.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.robustness                     # manufacturing tolerance analysis
python -m src.evaluate_researcher_method     # model comparison using the earlier paper's split
```

`robustness.py` uses random noise, so its numbers change slightly between runs, and it overwrites the saved results.

Four older scripts depend on helper functions that were later removed, so they don't run as they are: `explainability.py`, `sensitivity.py`, `models/baseline_svr.py` and `models/augmented_svr.py`. Saved outputs from the first two are included.
