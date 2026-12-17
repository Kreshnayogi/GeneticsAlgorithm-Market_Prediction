# CS:GO Skin Price Prediction with Genetic Algorithm Regression

A time-series regression-based pipeline and interactive **Streamlit** app that uses an **Elitist Genetic Algorithm (GA)** to optimize the coefficients of an autoregressive model forecasting Steam Marketplace CS:GO weapon skin price changes. Across 9 benchmark configurations on **AK-47 | The Empress** (May 2021 – Mar 2023), weekly aggregation with 7 lag parameters achieved the lowest Mean Squared Error (**0.001598**) in **2.53 seconds**.

## Interactive Streamlit Dashboard

Upload any Steam Marketplace price-history JSON (`ak-47-The-Empress.json`, `ak-47-asiimov.json`, or `ak-47-Point-Disarray.json` included), pick a date range, aggregation window, and lag count in the sidebar, and run live GA optimization:

| Upload & Time-Series Preview | Live GA Optimization & Prediction Overlay |
| :---: | :---: |
| ![Dashboard Upload View](assets/dashboard_upload.png) | ![Dashboard Results View](assets/dashboard_results.png) |

## Approach

- **Steam JSON Preprocessing:** Parses raw `[date, price, sales]` records into volume-weighted daily average prices, resamples to **Monthly**, **Bi-Weekly**, or **Weekly** medians, and computes period-over-period percentage price change.
- **Recursive Autoregressive Forecast:** Seeds the first `n` steps with actual percentage changes and rolls predictions forward using a linear combination of the previous `n` values with coefficients bounded in `[-1, 1]`.
- **Elitist GA Optimization (`geneticalgorithm`):** Evolves a population of 100 candidate coefficient vectors for up to 100 generations (`crossover_type='two_point'`, `crossover_probability=0.7`, `mutation_probability=0.0125`, `elit_ratio=0.01`, early stopping after 20 stagnant generations) to minimize MSE.

## Benchmark Results

Evaluated on **AK-47 | The Empress** (`2021-05-01` to `2023-03-31`; full parameter tables in [`Genetic Algorithm Result.pdf`](Genetic%20Algorithm%20Result.pdf)):

| Aggregation | Parameters (`n`) | Best MSE | Runtime (s) |
| :--- | :---: | :---: | :---: |
| Monthly | 10 | 0.002011 | 2.44 |
| Monthly | 7 | 0.002108 | 2.54 |
| Monthly | 5 | 0.002671 | 2.40 |
| Bi-Weekly | 10 | 0.002671 | 2.72 |
| Bi-Weekly | 7 | 0.002938 | 2.75 |
| Bi-Weekly | 5 | 0.003064 | 2.33 |
| Weekly | 10 | 0.001625 | 2.77 |
| **Weekly (Best)** | **7** | **0.001598** | **2.53** |
| Weekly | 5 | 0.001604 | 2.29 |

| Weekly GA Convergence (`n=5` notebook run) | Weekly Actual vs. Predicted (`n=5` notebook run) |
| :---: | :---: |
| ![Weekly GA Convergence](assets/weekly_ga_convergence.png) | ![Weekly Prediction](assets/weekly_prediction.png) |

**Key takeaway:** Weekly aggregation consistently produced the lowest MSE (~0.0016) across all lag counts while converging in under 3 seconds via early stopping. Because predictions roll forward recursively from prior predictions rather than ground truth, the fitted curves stay stable around the mean but under-react to sudden market spikes—a natural limitation of linear autoregressive rollouts on volatile virtual-item prices.

## Tech Stack

`Python 3` · `Streamlit` · `geneticalgorithm` · `Pandas` · `NumPy` · `scikit-learn` · `Matplotlib` · `Seaborn`

## Quick Start

```bash
pip install geneticalgorithm streamlit numpy pandas matplotlib seaborn scikit-learn pydeck
```

- **Run the interactive dashboard:**
  ```bash
  streamlit run dashboard.py
  ```
  Upload one of the included `ak-47-*.json` files and click **Run GA!**.
- **Run the experiments notebook:** Open and run [`Primary Notebook.ipynb`](Primary%20Notebook.ipynb).

---

**Team:** Bagus Alwan, Fathi Al Adha Hylmi, Kreshnayogi Dava Berliansyach, Louis Widi Anandaputra, Nadine Maharani Nur Sabila (2023) · **License:** [Apache-2.0](LICENSE)
