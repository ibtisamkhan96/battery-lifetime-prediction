# Battery Lifetime Prediction from the First 100 Cycles

Predicting how long a lithium-ion cell will last, using only data from its first 100 cycles out of a possible 2,000. A reproduction and honest stress-test of the 2019 *Nature Energy* result (Severson et al.), built end to end on the real MIT / Stanford / Toyota dataset.

**Headline:** one physically-motivated feature predicts cycle life with a correlation of **-0.90**, and a regularised model reaches **~13% error** on held-out cells, matching the published benchmark.

![The core result: one feature vs cycle life](figures/variance_vs_life.png)

---

## Why this matters

Cycling a battery to the end of its life takes months in a lab. If you can predict that lifetime from the first hundred cycles (a few days), you unlock faster manufacturing quality control, quicker R&D on new chemistries, and better second-life grading for used EV packs. Every gigafactory and battery research group works on some version of this problem.

## The three findings worth reading

1. **One feature does most of the work.** Capacity barely moves in 100 cycles, so it tells you almost nothing. But the *shape* of the discharge voltage curve shifts. Measuring how much that curve deforms between cycle 10 and cycle 100, then taking its variance, gives a single number that tracks lifetime with r = -0.90.

2. **Deep learning lost.** On this small dataset (115 usable cells), gradient boosting on the hand-built feature beat a neural network and a CNN that tried to learn features from the raw curve. When data is scarce, domain knowledge beats feature-learning. See the leaderboard below.

3. **The model interpolates, it does not extrapolate.** It holds at 13% error under cross-validation, but error jumps to 38% on a battery batch charged with fast-charging protocols it never saw in training. A model is only as trustworthy as the conditions it was trained on.

## Results

Five-fold cross-validation, mean absolute percentage error on cycle life (lower is better):

| Model | Input | CV MAPE |
| --- | --- | --- |
| Gradient Boosting | 8 hand-built features | **11.6%** |
| Random Forest | 8 hand-built features | 12.2% |
| ElasticNet (linear) | 8 hand-built features | 13.0% |
| MLP (PyTorch) | 8 hand-built features | 14.7% |
| 1D-CNN (PyTorch) | raw ΔQ(V) curve | 16.7% |

**Generalisation (leave-one-batch-out):** 14.0% and 12.2% on two batches, but **37.6% on the third**, which uses aggressive charging policies outside the training range. This out-of-distribution failure is diagnosed in the notebook (prediction bias, feature range, and policy mismatch all point the same way).

**Degradation forecasting (SciML):** a Universal Differential Equation (a physical decay law plus a small neural correction) forecasts the full state-of-health curve, including the sudden "knee" where cells collapse, with **9x lower error than smooth physics alone** (RMSE 0.0036 vs 0.0326 on a sharp-knee cell).

![UDE captures the degradation knee](figures/ude_fit.png)

## How it works (pipeline)

1. **Parse** the raw data. The files are MATLAB v7.3, which is HDF5 under the hood, so they are read with `h5py` and its reference-dereferencing, not `scipy.io.loadmat`.
2. **Clean** the cohort. Drop cells with no lifetime label, then drop cells that were stopped before reaching end-of-life (right-censored, unreliable labels). 139 raw cells become 121 clean ones.
3. **Engineer the ΔQ(V) feature.** For each cell, subtract the discharge capacity-voltage curve at cycle 10 from the one at cycle 100, and summarise it (variance, minimum). Add early-life features: capacity fade, internal resistance, charge time, temperature.
4. **Model.** ElasticNet, Random Forest, Gradient Boosting, a PyTorch MLP, and a 1D-CNN on the raw curve, all evaluated with the same cross-validation protocol.
5. **Stress-test.** Leave-one-batch-out generalisation to measure real robustness.
6. **Forecast dynamics.** A hand-rolled Universal Differential Equation for state-of-health trajectories.

## Dataset

The Severson dataset: 124 commercial LFP/graphite cells cycled to failure under 72 fast-charging policies. It is the canonical benchmark for battery-lifetime machine learning.

- **Canonical source:** Toyota Research Institute, https://data.matr.io/1/
- **Used here:** a Kaggle mirror (`itshpark/data-driven-prediction-of-battery-cycle`), which is easier to pull into Colab.

**An honest note on scope:** the mirror ships batches `2017-05-12`, `2018-02-20`, and `2018-04-12`, not the exact three batches used in the paper. So this is a faithful reproduction of the *method* and the *error range*, not a cell-for-cell reproduction of the paper's train/test split. The batch-generalisation results reflect this specific batch mix.

## Running it

Built and run entirely in Google Colab (free tier, T4 GPU only needed for the PyTorch and SciML steps).

1. Get a free Kaggle account and its API token (`kaggle.json` from Settings).
2. Open `battery_lifetime.ipynb` in Colab.
3. Run the cells top to bottom. The first cells mount Google Drive, pull the dataset from Kaggle into Drive (a one-time download that persists), and parse it.
4. Switch to a GPU runtime before the PyTorch section (the notebook says where).

**Stack:** Python, h5py, NumPy, pandas, scikit-learn, PyTorch, Matplotlib.

## Figures

| File | What it shows |
| --- | --- |
| `variance_vs_life.png` | The ΔQ(V) variance feature vs cycle life, r = -0.90 |
| `dQ_signature.png` | Why it works: a short-lived and a long-lived cell's ΔQ curves |
| `cycle_life_hist.png` | Distribution of cell lifetimes in the clean cohort |
| `parity_cv.png` | Predicted vs actual cycle life, every cell held out once |
| `fade_trajectories.png` | Capacity-fade curves showing the degradation knee |
| `ude_fit.png` | The Universal Differential Equation vs smooth physics |

## Limitations and what I would do next

- Small dataset. 115 cells is enough to reproduce the method but too few for deep learning to shine.
- No extrapolation to unseen charging protocols. Deploying this would need training data spanning the target conditions.
- The endpoint models predict *when* a cell dies; the SciML model forecasts *how* it fades. Joining them, predicting the knee's arrival from early data, is the open frontier.

## References

- K. A. Severson et al., "Data-driven prediction of battery cycle life before capacity degradation," *Nature Energy* 4, 383-391 (2019).

## Author

Ibtisam Ahmed Khan, Materials Engineer (BS in Materials Engineering, GIKI; Master of Engineering Management, Tsinghua University)
LinkedIn: https://www.linkedin.com/in/ibtisam-ahmed-khan
GitHub: https://github.com/ibtisamkhan96
