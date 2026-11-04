# Steam Item Price Prediction: Genetic Algorithm Regression

A machine learning pipeline that applies a **Genetic Algorithm (GA)** to optimize the parameters of an **autoregressive regression model** for forecasting CS:GO weapon skin price fluctuations using historical Steam Marketplace data. The GA evolves a population of coefficient sets to minimize prediction error on weekly percentage price-change series, producing an interpretable AR(n) model competitive across three time-aggregation granularities — with a best achieved **MSE of 0.001598** on weekly-aggregated data.

---

## 📸 Visual Results

### GA Algorithm Flowchart

| Genetic Algorithm Pipeline |
| :---: |
| ![GA Flowchart](assets/algorithm.png) |

---

### Monthly Aggregation

| Raw Price % Change | GA Convergence Curve | Actual vs. Predicted |
| :---: | :---: | :---: |
| ![Monthly Price Chart](assets/monthly_price_chart.png) | ![Monthly GA Convergence](assets/monthly_ga_convergence.png) | ![Monthly Prediction](assets/monthly_prediction.png) |

### Bi-Weekly Aggregation

| Raw Price % Change | GA Convergence Curve | Actual vs. Predicted |
| :---: | :---: | :---: |
| ![Bi-Weekly Price Chart](assets/biweekly_price_chart.png) | ![Bi-Weekly GA Convergence](assets/biweekly_ga_convergence.png) | ![Bi-Weekly Prediction](assets/biweekly_prediction.png) |

### Weekly Aggregation

| Raw Price % Change | GA Convergence Curve | Actual vs. Predicted |
| :---: | :---: | :---: |
| ![Weekly Price Chart](assets/weekly_price_chart.png) | ![Weekly GA Convergence](assets/weekly_ga_convergence.png) | ![Weekly Prediction](assets/weekly_prediction.png) |

---

### Interactive Streamlit Dashboard

| File Upload & Data Preview | GA Results & Prediction Overlay |
| :---: | :---: |
| ![Dashboard Upload View](assets/dashboard_upload.png) | ![Dashboard Results View](assets/dashboard_results.png) |

---

## 🚀 Features & Highlights

* **Genetic Algorithm Parameter Optimization:** Evolves a population of AR coefficient vectors over 100 generations using two-point crossover, mutation, and elitism to minimize the Mean Squared Error of autoregressive predictions on price-change time series.
* **Autoregressive Regression Model:** Models the weekly percentage price change $\Delta p_t$ as a linear combination of its own $n$ lagged values:

$$\Delta p_t = \theta_1 \Delta p_{t-1} + \theta_2 \Delta p_{t-2} + \cdots + \theta_n \Delta p_{t-n}$$

  where $\boldsymbol{\theta} = [\theta_1, \ldots, \theta_n]$ is the parameter vector optimized by the GA, with each $\theta_i \in [-1, 1]$.

* **Three Time Aggregations:** Supports Monthly, Bi-Weekly, and Weekly price-change aggregation modes, enabling analysis across different market timescales.
* **Steam Marketplace JSON Parsing:** Ingests the native Steam price history API format — arrays of `[date, price, volume]` — and converts them to daily grouped, then period-aggregated percentage change series.
* **Interactive Streamlit Dashboard:** Upload any Steam JSON price file, configure the date range, aggregation mode, and AR parameter count via sidebar, then click **Run GA!** to execute optimization and visualize actual vs. predicted overlays in real time.

---

## 🛠️ Tech Stack & Dependencies

* **Python 3**
* **`geneticalgorithm`** — GA optimization engine; wraps the fitness function and handles population evolution, crossover, mutation, and convergence
* **`streamlit`** — Interactive web dashboard for live GA execution and result visualization
* **`numpy`** — Array operations, lag matrix construction, and MSE computation
* **`pandas`** — JSON parsing, date indexing, groupby aggregation, and percentage change calculation
* **`matplotlib`** & **`seaborn`** — Convergence curves, price series plots, and actual vs. predicted overlays
* **`scikit-learn`** (`sklearn`) — `mean_squared_error` for fitness evaluation

---

## 📂 Project Architecture

```plaintext
GeneticsAlgorithm-Regression_Model/
├── assets/
│   ├── algorithm.png                  # GA pipeline flowchart
│   ├── monthly_price_chart.png        # Monthly raw % change series
│   ├── monthly_ga_convergence.png     # Monthly GA convergence curve
│   ├── monthly_prediction.png         # Monthly actual vs. predicted
│   ├── biweekly_price_chart.png       # Bi-Weekly raw % change series
│   ├── biweekly_ga_convergence.png    # Bi-Weekly GA convergence curve
│   ├── biweekly_prediction.png        # Bi-Weekly actual vs. predicted
│   ├── weekly_price_chart.png         # Weekly raw % change series
│   ├── weekly_ga_convergence.png      # Weekly GA convergence curve
│   └── weekly_prediction.png          # Weekly actual vs. predicted
├── ak-47-Point-Disarray.json          # Steam price history — AK-47 | Point Disarray
├── ak-47-The-Empress.json             # Steam price history — AK-47 | The Empress
├── ak-47-asiimov.json                 # Steam price history — AK-47 | Asiimov
├── Algorithm.png                      # Original GA flowchart (root copy)
├── Genetic Algorithm Result.pdf       # Full experimental results table
├── Primary Notebook.ipynb             # Main Jupyter notebook (all GA runs)
├── dashboard.py                       # Streamlit interactive dashboard
├── LICENSE                            # MIT License
└── README.md                          # Project documentation
```

### Pipeline Overview ([`Primary Notebook.ipynb`](Primary%20Notebook.ipynb))

1. **Data Ingestion:**
   * Loads Steam Marketplace JSON (`list_of_dates`, `prices`, `volumes` arrays).
   * Parses date strings → `datetime`, constructs a daily `price` series grouped by date.
2. **Aggregation & Feature Engineering:**
   * Groups daily prices into the selected period (Monthly / Bi-Weekly / Weekly).
   * Computes period-over-period **percentage price change** as the target series $\Delta p_t$.
3. **AR Lag Matrix Construction:**
   * Builds design matrix $X$ where row $t$ contains $[\Delta p_{t-1}, \ldots, \Delta p_{t-n}]$ and target $y = \Delta p_t$.
4. **GA Fitness Evaluation:**
   * Fitness function: $\text{MSE}(\boldsymbol{\theta}) = \frac{1}{T} \sum_{t} (\Delta p_t - \boldsymbol{\theta}^\top \mathbf{x}_t)^2$
   * GA minimizes MSE over the bounded parameter space $[-1, 1]^n$.
5. **Result Visualization:**
   * Plots raw price series, GA convergence curve, and actual vs. predicted overlay per aggregation mode.

### GA Configuration

```python
algorithm_param = {
    'max_num_iteration':            100,
    'population_size':              100,
    'mutation_probability':         0.0125,
    'elit_ratio':                   0.01,
    'crossover_probability':        0.7,
    'parents_portion':              0.8,
    'crossover_type':               'two_point',
    'max_iteration_without_improv': 20,
}
# Variable bounds: [-1, 1] per parameter (n parameters total)
```

---

## 📊 Evaluation & Results

Full experimental results across all aggregation modes and AR parameter counts:

| Aggregation | Parameters (n) | Best MSE | Time (s) |
| :--- | :---: | :---: | :---: |
| Monthly | 10 | 0.002011 | 2.44 |
| Monthly | 7 | 0.002108 | 2.54 |
| Monthly | 5 | 0.002671 | 2.40 |
| Bi-Weekly | 10 | 0.002671 | 2.72 |
| Bi-Weekly | 7 | 0.002938 | 2.75 |
| Bi-Weekly | 5 | 0.003064 | 2.33 |
| **Weekly** | **10** | 0.001625 | 2.77 |
| **Weekly** | **7** | **0.001598** | **2.53** |
| **Weekly** | **5** | 0.001604 | 2.29 |

> **Best configuration:** Weekly aggregation with **7 AR parameters** achieves the lowest MSE of **0.001598** in **2.53 seconds**, striking the optimal balance between model expressiveness and training efficiency.

---

## 🖥️ Interactive Dashboard ([`dashboard.py`](dashboard.py))

The Streamlit dashboard enables end-to-end GA regression without writing any code:

1. **Upload** a Steam price history JSON file (e.g., `ak-47-asiimov.json`).
2. **Configure** via the sidebar:
   * Date range filter
   * Aggregation mode (Monthly / Bi-Weekly / Weekly)
   * Number of AR parameters $n$
3. **Inspect** the raw percentage price-change chart.
4. **Click "Run GA!"** — the GA optimizes $\boldsymbol{\theta}$ and overlays the predicted vs. actual series.

---

## 🚀 Getting Started

### Prerequisites

Install the required Python packages:

```bash
pip install geneticalgorithm streamlit numpy pandas matplotlib seaborn scikit-learn
```

### Running the Notebook

```bash
cd GeneticsAlgorithm-Regression_Model
jupyter notebook "Primary Notebook.ipynb"
```

Run all cells to reproduce the Monthly, Bi-Weekly, and Weekly GA experiments and generate all result plots.

### Running the Dashboard

```bash
cd GeneticsAlgorithm-Regression_Model
streamlit run dashboard.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser, upload one of the included JSON files, and run the GA interactively.

---

## 👥 Authors

* **Bagus**
* **Hylmi**
* **Kreshnayogi Dava Berliansyach**
* **Louis**
* **Nadine**

*Universitas Gadjah Mada — 2023*
