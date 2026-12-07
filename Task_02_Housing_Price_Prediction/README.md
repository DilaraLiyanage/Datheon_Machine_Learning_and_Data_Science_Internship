# Task 02 — California Housing Price Prediction

**Datheon Machine Learning & Data Science Internship**

## 1. Project Overview

This project investigates the prediction of median house values in California using supervised machine learning regression techniques.

Three regression models were developed and evaluated:

- Ordinary Least Squares (OLS) Linear Regression
- Ridge Regression (L2 regularization)
- Lasso Regression (L1 regularization)

The project includes exploratory data analysis, missing-value handling, categorical encoding, numerical scaling, feature engineering, hyperparameter tuning, cross-validation, model comparison, and residual analysis.

A key objective was to develop a reproducible regression workflow while preventing preprocessing data leakage.

**Provisional selected model:** Ridge Regression with `alpha=1.0`, based on the lowest reported mean cross-validation RMSE.

The observed improvement over OLS was very small and should not be interpreted as a meaningful performance advantage.

## 2. Dataset

**Dataset:** California Housing

**Source:** Aurélien Géron's *Hands-On Machine Learning* repository

**Original CSV:** [housing.csv](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv)

**Local dataset:** [`data/housing.csv`](data/housing.csv)

### Dataset Characteristics

| Property | Value |
|---|---|
| Observations | 20,640 |
| Columns | 10 |
| Input features | 9 |
| Numerical input features | 8 |
| Categorical input features | 1 |
| Target variable | `median_house_value` |
| Missing values | 207 in `total_bedrooms` |
| Exact duplicate rows | 0 |

The target variable represents the recorded median house value for a California district.

### Target Summary

| Statistic | Value |
|---|---:|
| Mean | $206,855.82 |
| Median | $179,700.00 |
| Maximum recorded value | $500,001.00 |
| Observations at maximum | 965 |
| Percentage at maximum | 4.68% |

The concentration of observations at the maximum indicates upper-end target capping, which limits the observable variation among expensive housing districts.

## 3. Exploratory Data Analysis

The exploratory analysis examined numerical distributions, categorical characteristics, geographical patterns, and feature correlations.

### 3.1 Target Distribution

The mean house value was higher than the median, suggesting a right-skewed target distribution.

The dataset also contains a noticeable concentration at the maximum recorded house value.

![Target Distribution](outputs/housing_target_distribution.png)

![Target Box Plot](outputs/housing_target_boxplot.png)

### 3.2 Numerical Feature Distributions

Histograms and density curves were generated for the eight numerical predictors to examine their distributions, scales, skewness, and possible unusual observations.

![Numerical Feature Distributions](outputs/housing_numerical_feature_distributions.png)

### 3.3 Ocean Proximity Analysis

Housing districts were grouped according to their `ocean_proximity` category.

| Ocean proximity | Observations | Mean house value |
|---|---:|---:|
| &lt;1H OCEAN | 9,136 | $240,084.29 |
| INLAND | 6,551 | $124,805.39 |
| NEAR OCEAN | 2,658 | $249,433.98 |
| NEAR BAY | 2,290 | $259,212.31 |
| ISLAND | 5 | $380,440.00 |

The categories showed differences in recorded house values.

The `ISLAND` category contained only five observations, so its summary statistics should be interpreted cautiously.

![Ocean Proximity Analysis](outputs/housing_ocean_proximity_analysis.png)

### 3.4 Geographical Analysis

Longitude and latitude were used to visualize the geographical distribution of recorded house values.

The geographical analysis supported investigating location-related variables as predictive features, without establishing causal relationships.

![Geographical Distribution](outputs/housing_geographical_distribution.png)

### 3.5 Correlation Analysis

Pearson correlation analysis was performed to examine linear relationships between numerical variables.

The strongest observed target-related correlation was:

**`median_income` vs `median_house_value`: r = 0.6881**

Seven pairs of numerical predictors had absolute correlations of at least 0.80.

The strongest relationships included:

| Feature pair | Pearson correlation |
|---|---:|
| total_bedrooms — households | 0.9797 |
| total_rooms — total_bedrooms | 0.9304 |
| longitude — latitude | -0.9247 |
| total_rooms — households | 0.9185 |
| population — households | 0.9072 |
| total_bedrooms — population | 0.8777 |
| total_rooms — population | 0.8571 |

These correlations provided a reason to investigate regularized regression methods.

![Correlation Heatmap](outputs/housing_correlation_heatmap.png)

![Feature-Target Relationships](outputs/housing_feature_target_relationships.png)

## 4. Data Preprocessing

### 4.1 Train-Test Split

The dataset was divided into training and testing subsets using Scikit-Learn's `train_test_split()`.

| Subset | Observations | Percentage |
|---|---:|---:|
| Training | 16,512 | 80% |
| Testing | 4,128 | 20% |

**Random state:** `42`

The training subset was used for preprocessing development, cross-validation, and hyperparameter tuning.

The testing subset was reserved for held-out evaluation.

### 4.2 Missing-Value Imputation

The `total_bedrooms` feature contained 207 missing observations.

The missing values were handled using median imputation fitted exclusively on the training data.

**Learned training median:** `437.00`

An unusual characteristic of the dataset was that all 207 originally missing bedroom values occurred in the seed-42 testing subset.

Additional investigation confirmed that the local dataset was byte-for-byte identical to the referenced published CSV.

The reason for the exact alignment between missing observations and the seed-42 test subset remains unresolved.

This limitation was documented rather than changing the random seed based on test-set missingness.

### 4.3 Categorical Encoding

The `ocean_proximity` feature was encoded using Scikit-Learn's `OneHotEncoder`.

The encoder was configured with:

- `drop="first"`
- `handle_unknown="ignore"`

The reference category was `&lt;1H OCEAN`.

### 4.4 Numerical Scaling

Numerical features were standardized using `StandardScaler`.

The scaler was fitted using training data only.

Scaling was included to support consistent regularization of the numerical features in Ridge and Lasso Regression.

### 4.5 Feature Engineering

Three additional numerical features were created:

| Engineered feature | Calculation |
|---|---|
| Rooms per household | `total_rooms / households` |
| Bedrooms per room | `total_bedrooms / total_rooms` |
| Population per household | `population / households` |

Division-by-zero cases were handled without introducing infinite values.

The resulting feature set contained:

- 11 numerical predictors, including engineered features
- 4 one-hot encoded categorical predictors
- **15 processed features in total**

### 4.6 Integrated Preprocessing Pipeline

The preprocessing workflow was implemented using:

- `FunctionTransformer`
- `SimpleImputer`
- `StandardScaler`
- `OneHotEncoder`
- `ColumnTransformer`
- `Pipeline`

Feature engineering was applied before numerical and categorical preprocessing.

The full preprocessing pipeline was included inside regression pipelines so that transformations were fitted independently within each cross-validation training fold.

## 5. Regression Models

### 5.1 Ordinary Least Squares Linear Regression

OLS Linear Regression was used as the initial baseline.

Five-fold cross-validation was performed on the training subset.

### 5.2 Ridge Regression

Ridge Regression was evaluated to investigate whether L2 regularization improved prediction performance and coefficient stability.

Seven alpha values were evaluated:

`0.01, 0.1, 1, 10, 100, 1000, 10000`

GridSearchCV selected:

**Best alpha: 1.0**

### 5.3 Lasso Regression

Lasso Regression was evaluated to investigate L1 regularization and potential feature selection.

The same seven alpha candidates and five-fold cross-validation strategy were used.

GridSearchCV selected:

**Best alpha: 10.0**

The selected Lasso model retained all 15 processed feature coefficients, meaning that no coefficients were reduced to exactly zero.

## 6. Model Comparison

The models were compared using five-fold cross-validation on the training subset.

| Model | Mean MAE | Mean RMSE | Mean R² |
|---|---:|---:|---:|
| OLS Linear Regression | $48,879.91 | $67,858.78 | 0.6552 |
| Ridge Regression | $48,876.43 | **$67,848.38** | 0.6553 |
| Lasso Regression | $48,878.69 | $67,851.39 | 0.6553 |

**Primary selection metric:** Mean cross-validation RMSE.

Ridge achieved the lowest reported RMSE, improving on OLS by approximately $10.40, or 0.0153%.

However, Ridge and Lasso each performed better than OLS in only one of the five validation folds.

The observed differences were very small. Therefore, the results do not establish a substantial or statistically significant advantage for either regularized method.

Ridge was retained as the provisional selected model under the predefined RMSE criterion.

The reported tuned-model cross-validation scores may contain selection bias because the same validation folds were used to select hyperparameters and summarize their performance.

![Regression Model Comparison](outputs/housing_regression_model_comparison.png)

## 7. Held-Out Test Evaluation

The selected Ridge Regression model (`alpha=1.0`) was evaluated on the 4,128 held-out testing observations.

The fitted model and preprocessing pipeline were not modified using test-set results.

### Final Ridge Performance

| Metric | Test result |
|---|---:|
| MAE | $49,653.25 |
| RMSE | $69,136.26 |
| R² | 0.635242 |

The test RMSE was approximately 1.90% higher than Ridge's mean cross-validation RMSE.

The model explained approximately 63.5% of the target variation in the held-out test observations, as measured by R².

Substantial prediction errors remained.

## 8. Residual Analysis

Residuals were calculated as:

`Residual = Actual Value - Predicted Value`

| Statistic | Result |
|---|---:|
| Mean residual | +$785.17 |
| Residual skewness | +1.0689 |
| Underpredictions | 1,781 |
| Overpredictions | 2,347 |

The positive mean residual indicates a small average underprediction.

The positive skewness indicates a longer positive residual tail, consistent with some relatively large underprediction errors.

Although overpredictions were more frequent, the positive residuals were sufficiently large to produce a positive overall mean.

The residual diagnostics included actual-versus-predicted values, residuals versus predicted values, residual distribution, and absolute errors.

![Ridge Residual Diagnostics](outputs/housing_ridge_residual_diagnostics.png)

## 9. Missing-Value Subgroup Analysis

The held-out test observations were divided into two groups based on whether their bedroom measurements were originally missing.

| Metric | Originally missing | Originally observed |
|---|---:|---:|
| Observations | 207 | 3,921 |
| MAE | $48,976.56 | $49,688.98 |
| RMSE | $67,869.07 | $69,202.52 |

The missing-bedroom subgroup had approximately $712.42 lower MAE and $1,333.45 lower RMSE.

Therefore, observations requiring bedroom imputation did not have higher average prediction errors in this test set.

This finding does not establish that median imputation improved model performance. The groups may differ in characteristics other than bedroom-data availability.

![Missing-Value Subgroup Analysis](outputs/housing_ridge_missing_value_subgroups.png)

## 10. Limitations

The main limitations of the project are:

1. **Linear modelling assumptions:** OLS, Ridge, and Lasso may not capture complex nonlinear relationships and feature interactions.

2. **Target-value capping:** House values are capped at a recorded maximum of $500,001, limiting the observable variation among expensive districts.

3. **Strongly correlated predictors:** Several numerical input features contain overlapping information. Regularization produced only marginal improvements under the investigated configurations.

4. **Unusual missing-value distribution:** All 207 missing bedroom observations occurred in the test subset for `random_state=42`. The cause of this alignment remains unknown.

5. **Hyperparameter-selection bias:** Ridge and Lasso performance summaries were obtained using the folds involved in hyperparameter selection. Nested cross-validation could provide a more independent performance estimate.

6. **Random geographical splitting:** Nearby districts can share characteristics, so random splitting may not represent performance in entirely unseen geographical regions.

7. **Limited model families:** The project evaluated only OLS, Ridge, and Lasso rather than nonlinear or ensemble regression methods.

8. **No causal conclusions:** Correlations and subgroup differences were analyzed descriptively and do not establish causal effects.

## 11. Project Structure

```text
Task_02_Housing_Price_Prediction/
├── data/
│   └── housing.csv
├── notebooks/
│   └── housing_price_prediction.ipynb
├── outputs/
│   ├── housing_target_distribution.png
│   ├── housing_target_boxplot.png
│   ├── housing_numerical_feature_distributions.png
│   ├── housing_ocean_proximity_analysis.png
│   ├── housing_geographical_distribution.png
│   ├── housing_correlation_heatmap.png
│   ├── housing_feature_target_relationships.png
│   ├── housing_linear_regression_cv_folds.csv
│   ├── housing_linear_regression_cv_summary.csv
│   ├── housing_ridge_alpha_comparison.csv
│   ├── housing_ridge_cv_summary.csv
│   ├── housing_lasso_alpha_comparison.csv
│   ├── housing_lasso_cv_summary.csv
│   ├── housing_lasso_coefficients.csv
│   ├── housing_regression_model_comparison.png
│   ├── housing_regression_model_comparison.csv
│   ├── housing_regression_fold_comparison.csv
│   ├── housing_ridge_test_metrics.csv
│   ├── housing_ridge_test_predictions.csv
│   ├── housing_ridge_residual_diagnostics.png
│   ├── housing_ridge_residual_summary.csv
│   ├── housing_ridge_largest_errors.csv
│   ├── housing_ridge_missing_value_subgroups.png
│   ├── housing_ridge_subgroup_metrics.csv
│   └── housing_ridge_subgroup_predictions.csv
└── README.md
```

## 12. How to Run

### Prerequisites

- Python 3
- Jupyter Notebook or VS Code with Jupyter support
- Python dependencies listed in the repository's root `requirements.txt`

### Setup

Clone the repository:

```bash
git clone https://github.com/DilaraLiyanage/Datheon_Machine_Learning_and_Data_Science_Internship.git
```

Navigate to the repository:

```bash
cd Datheon_Machine_Learning_and_Data_Science_Internship
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Open the notebook:

`Task_02_Housing_Price_Prediction/notebooks/housing_price_prediction.ipynb`

Select the project's Python environment and execute the notebook cells sequentially.

The notebook supports locating the dataset from the repository root or the Task 02 notebook directory.

Generated plots and CSV outputs are saved in `Task_02_Housing_Price_Prediction/outputs/`.

## 13. Conclusion

This project developed a reproducible machine learning workflow for California housing price prediction using OLS, Ridge, and Lasso regression.

The work included exploratory analysis, missing-value handling, categorical encoding, feature scaling, engineered housing ratios, training-only cross-validation, hyperparameter tuning, and held-out test evaluation.

Ridge Regression achieved the lowest reported mean cross-validation RMSE, but its advantage over OLS and Lasso was negligible.

The selected Ridge model achieved a held-out test MAE of $49,653.25, RMSE of $69,136.26, and R² of approximately 0.6352.

Residual analysis and a separate missing-value subgroup comparison provided additional insight into the model's limitations.

The project highlights the importance of preventing data leakage, documenting unexpected data characteristics, and avoiding exaggerated conclusions from small performance differences.

Future work could investigate nonlinear regression models, alternative validation strategies, and more detailed analysis of missing-data patterns.

---

**Project:** Datheon Machine Learning & Data Science Internship

**Task:** 02 — California Housing Price Prediction

**Techniques:** Exploratory Data Analysis, Feature Engineering, Scikit-Learn Pipelines, OLS, Ridge, Lasso, GridSearchCV, Cross-Validation, Regression Evaluation

**Status:** Analysis and evaluation completed.