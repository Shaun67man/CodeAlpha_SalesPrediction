# CodeAlpha_SalesPrediction

**CodeAlpha Data Science Internship — Task 4: Sales Prediction Using Python**

Forecast product sales from advertising spend across **TV**, **Radio**, and **Newspaper** channels, quantify cross-channel synergy, and deliver actionable marketing budget recommendations.

---

## Project Structure

```text
CodeAlpha_SalesPrediction/
├── data/
│   └── Advertising.csv                   # Kaggle Advertising dataset (200 campaigns)
├── outputs/
│   ├── eda_channel_relationships.png     # Scatter/regression plots + correlation heatmap
│   ├── model_comparison.png              # Test R² & RMSE across 6 regression models
│   ├── actual_vs_predicted.png           # Actual vs. Predicted sales + residual plot
│   ├── advertising_impact_analysis.png   # Permutation importance & channel sensitivity curves
│   ├── metrics_summary.json              # Structured EDA, F-test, model & simulation stats
│   └── best_model.pkl                    # Serialized best Scikit-learn pipeline
├── src/
│   ├── __init__.py
│   └── sales_predictor.py                # Cleaning, feature selection, modeling, simulation
├── tests/
│   └── test_sales_predictor.py           # Automated unit tests
├── sales_prediction.ipynb                # Executed Jupyter notebook with inline visuals
├── main.py                               # CLI entry point
├── requirements.txt
└── README.md
```

---

## Dataset

- **Source:** [Kaggle Advertising Dataset (`bumba5341/advertisingcsv`)](https://www.kaggle.com/datasets/bumba5341/advertisingcsv)
- **Records:** 200 advertising campaigns across 3 channels (`TV`, `Radio`, `Newspaper` in `$1,000s`) predicting `Sales` (`1,000s` of units).
- **Cleaning:** Dropped the `Unnamed: 0` artifact index column; verified `0` missing values and `0` duplicate rows.

---

## Feature Selection & Regression Findings

- **Correlations with Sales:** `Total_Spend` (`0.8677`), `TV` (`0.7822`), `Radio` (`0.5762`), `Newspaper` (`0.2283`).
- **Univariate F-Test (Training Split, n=160):**
  - `TV`: `F = 228.466` ($p = 1.68 \times 10^{-32}$)
  - `Radio`: `F = 85.416` ($p = 1.57 \times 10^{-16}$)
  - `Newspaper`: `F = 9.476` ($p = 0.0025$)
- **Multivariate OLS Coefficients (units per `$1k`):** `TV = 0.0447`, `Radio = 0.1892`, `Newspaper = 0.0028` (once TV and Radio are accounted for, Newspaper contributes virtually zero marginal lift).

---

## Model Comparison (80/20 Split, 5-Fold CV on Train)

| Model | 5-Fold CV $R^2$ | Test $R^2$ | Test RMSE | Test MAE |
| --- | :---: | :---: | :---: | :---: |
| **Polynomial (Deg 2) + Ridge** | **0.9771 ± 0.0219** | **0.9878** | **0.6210** | **0.4848** |
| Gradient Boosting (150 trees) | 0.9685 ± 0.0122 | 0.9829 | 0.7337 | 0.6127 |
| Random Forest (200 trees) | 0.9662 ± 0.0126 | 0.9818 | 0.7577 | 0.6289 |
| Linear Regression | 0.8703 ± 0.0718 | 0.8994 | 1.7816 | 1.4608 |
| Ridge Regression (`alpha=1.0`) | 0.8705 ± 0.0703 | 0.8988 | 1.7872 | 1.4643 |
| Lasso Regression (`alpha=0.1`) | 0.8726 ± 0.0672 | 0.8983 | 1.7913 | 1.4613 |

Adding degree-2 polynomial interaction features (`TV × Radio` synergy and `TV²` diminishing returns) reduces Test RMSE from **1.7816** (plain Linear Regression) down to **0.6210** (`Test R² = 0.9878`).

---

## Actionable Marketing Insights

1. **Prioritize TV + Radio Synergy:** Permutation importance on the best model is **1.3770** for `TV`, **0.5653** for `Radio`, and **0.0002** for `Newspaper`.
2. **Marginal Lift (`+$10k` spend from median campaign):**
   - `Radio`: **+1.9369k** units (highest marginal ROI per dollar)
   - `TV`: **+0.4205k** units (broadest scale, diminishing returns above `~$220k`)
   - `Newspaper`: **+0.0389k** units (statistically negligible return)
3. **Zero-Cost Budget Reallocation Simulation:** Shifting **`$20k`** from `Newspaper` evenly into `TV` and `Radio` at the median spend profile increases projected sales from **14.61k** to **16.96k units** (**+2.35k units** / `+16.1%` lift with zero additional ad spend).

---

## How to Run

```bash
.\.venv\Scripts\Activate.ps1
python main.py
pytest -v
```
