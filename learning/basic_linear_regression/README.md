# Salary Prediction with Simple Linear Regression

A beginner-friendly project that predicts salary from years of experience
using simple (single-feature) linear regression.

## Dataset

- Source: [Salary dataset on Kaggle](https://www.kaggle.com/datasets/rsadiq/salary/data)
- 35 rows, 2 columns: `YearsExperience` (feature) and `Salary` (target)
- No missing values

## Approach

1. Exploratory analysis: summary statistics, box plots, scatter and regression plots
2. 80/20 train/test split (`random_state=42`)
3. Fit `LinearRegression` and compare against a `DummyRegressor` (mean) baseline
4. 5-fold cross-validation for a more reliable estimate
5. Residual plots to check the linearity assumption

## Results

| Evaluation | MAE | RMSE | R² |
|---|---|---|---|
| Test set (7 rows) | ~6,692 | ~7,467 | 0.89 |
| Baseline (mean) | ~24,568 | ~26,590 | -0.38 |
| 5-fold CV (mean) | ~5,310 | ~6,227 | 0.95 |

Fitted model: `Salary ≈ 29,079 + 8,579 × YearsExperience`

## Limitations

The dataset is small (35 rows), so a single train/test split is noisy,
which is why cross-validation is included. The model uses one feature
only and shouldn't be used for real salary decisions.

## How to run

1. Install dependencies: `pip install kagglehub pandas numpy matplotlib seaborn scikit-learn`
2. Open `basic_salary.ipynb` in Jupyter or Google Colab and run all cells
   (the dataset is downloaded automatically via `kagglehub`).
