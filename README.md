# Real Estate ML — Regression From Scratch

Predict Ames, Iowa house sale prices using **Linear Regression, Ridge, Lasso, and Polynomial Feature Expansion**, implemented with NumPy rather than scikit-learn. Includes 5-fold cross-validation, diagnostics, and an interactive Streamlit dashboard.

## Screenshots

> Add screenshots once you run the dashboard on Kaggle’s `train.csv`. Replace these placeholders with your images.

**Dashboard overview**

![Dashboard overview — add screenshot here](docs/screenshots/dashboard-overview.png)

**Actual vs predicted price / residual diagnostics**

![Model diagnostics — add screenshot here](docs/screenshots/model-diagnostics.png)

**Property price predictor**

![Price predictor — add screenshot here](docs/screenshots/property-predictor.png)

**Five-fold CV comparison**

![Cross-validation — add screenshot here](docs/screenshots/cross-validation.png)

## Project structure

```text
real_estate_ml/
├── src/real_estate_ml/
│   ├── regression.py             # OLS, Ridge, Lasso
│   ├── polynomial_features.py     # Polynomial and interaction features
│   ├── polynomial_pipeline.py     # Training-only scaling + feature expansion
│   ├── cross_validation.py       # K-fold splitting and regression model selection
│   ├── polynomial_cv.py          # Joint degree/model/alpha tuning
│   ├── dashboard_utils.py        # Data preparation, dashboard helpers
│   └── visualizations.py         # Diagnostic PNG exports
├── scripts/
│   ├── train_housing.py
│   └── train_polynomial_housing.py
├── dashboard/
│   └── app.py
├── tests/
│   ├── test_regression.py
│   ├── test_cross_validation.py
│   ├── test_polynomial.py
│   ├── test_visualizations.py
│   └── test_dashboard_utils.py
├── data/                      # Kaggle train.csv (not committed)
├── plots/                     # Generated plots
├── pyproject.toml
└── requirements-dashboard.txt
```

## Getting started

Install from the repository root (editable install makes imports work in `scripts/`, `tests/`, and `dashboard/`):

```bash
python -m pip install -e '.[dashboard]'
```

Download the Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) dataset and place its labeled `train.csv` in `data/train.csv`. The unlabeled Kaggle `test.csv` is **not** used for scoring.

The original tests are executable Python scripts rather than unittest test cases. Run them individually:

```bash
python tests/test_regression.py
python tests/test_cross_validation.py
python tests/test_polynomial.py
python tests/test_visualizations.py
python tests/test_dashboard_utils.py
```

Train and compare polynomial models:

```bash
python scripts/train_polynomial_housing.py data/train.csv --plots
python scripts/train_polynomial_housing.py data/train.csv --plots --plot-dir plots
```

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

You can also upload `train.csv` from the dashboard sidebar without placing it in `data/`. Run commands from the repository root.

## Approach

- **OLS:** minimize squared prediction error using NumPy's least-squares solver.
- **Ridge:** add an L2 penalty and solve the resulting linear system; the intercept is unpenalized.
- **Lasso:** apply coordinate descent and soft-thresholding for sparse weights.
- **Feature expansion:** add polynomial powers and interactions up to degree 3.
- **5-fold CV:** choose model family, degree, and regularization strength using only training data. Reserve 20% of labeled data for final evaluation.
- **Metrics:** MAE, RMSE, R², and residual plots.

## Engineering challenges and solutions

These are **implementation challenges addressed in the project**, rather than claims about specific personal debugging incidents.

1. **Feature scales vary widely** (for example, square footage versus quality scores). **Solution:** learn mean and standard deviation from the training split and reuse them for validation/test data.
2. **Polynomial features can explode in magnitude and number.** **Solution:** standardize before and after polynomial expansion and compare degree 1–3 using cross-validation.
3. **Lasso has no simple OLS-style matrix solution.** **Solution:** implement cyclic coordinate descent with soft-thresholding, which can zero irrelevant coefficients.
4. **Model tuning can leak information from the test set.** **Solution:** isolate an 80/20 holdout; perform CV and all feature scaling on the training portion only.
5. **Moving Python scripts into subfolders can break imports.** **Solution:** convert reusable code into an installable `src/real_estate_ml` package and use absolute package imports.

## Limitations and future work

The initial model uses six numeric Ames property features and excludes neighborhood and other categorical variables. Results reflect a historical dataset and should not be treated as current appraisal prices. Future improvements: add categorical encodings, repeatable experiment reporting, uncertainty intervals, and more robust outlier analyses.
