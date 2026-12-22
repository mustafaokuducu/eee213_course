# Data and model — Predicting primary energy use per person

**Question.** How well can a country's primary energy use per person (kWh/person) be predicted from economic and energy-access indicators, and which supervised model does it best?

All numbers on this page are printed by `python code/model.py` (full output: [`code/model_output.txt`](code/model_output.txt)).

## 1. Data card

| Item | Value |
|---|---|
| Name | Global Data on Sustainable Energy (2000–2020) |
| Source | A. Tanwar, Kaggle, 2023 — https://www.kaggle.com/datasets/anshtanwar/global-data-on-sustainable-energy (compiled mainly from the World Bank, the International Energy Agency and Our World in Data) |
| Licence | CC BY 4.0 — the source is credited here and in `data/README.md`; the file is unchanged except for its name |
| File | `data/global-data-on-sustainable-energy.csv` |
| Size | 3649 rows, 21 columns, 176 countries, years 2000–2020; one row = one country in one year |
| Target | Primary energy consumption per person, kWh/person (no missing values) |
| Features used | GDP per person (US$), access to electricity (% of population), access to clean cooking fuels (% of population), renewable share of final energy use (%), low-carbon share of electricity (%), latitude (degrees), year |
| Task | Supervised regression |

## 2. EDA decisions

1. **Target:** primary energy use per person, because it has no missing values and is a physical quantity with a unit (kWh/person).
2. **Tuvalu removed** (21 rows): its target is 0 in every year, which is a recording error, not real energy use; 3628 rows remain.
3. **Energy intensity (MJ per US$ of GDP) not used:** it is energy divided by GDP, so together with GDP per person it would give the target almost directly (leakage).
4. **CO₂ emissions (kt) and electricity totals (TWh) not used:** they are country totals that grow with population, which is not in the data, and CO₂ is produced by the energy use itself.
5. **Two columns not used because more than half is missing:** financial flows (57 % missing) and renewables as % of primary energy (59 % missing).
6. **Rows with a missing value in a used column removed:** 3007 rows from 154 countries remain; no exact duplicate rows were found.
7. **Target kept on its original scale** (no log), so every error is in kWh/person.
8. **Scaling inside the pipeline:** polynomial regression and k-NN standardise the features with a `StandardScaler` that is fitted on the training folds only.

## 3. Split rule and random seed

- **Grouped by country.** Each country has up to 21 very similar yearly rows, so a random row split would put the same country in both sets. Whole countries are therefore assigned: 20 % of the countries go to the test set (`GroupShuffleSplit`, `test_size=0.2`).
- **Result:** training 2412 rows / 123 countries, test 595 rows / 31 countries.
- **Cross-validation:** 5 folds, grouped by country, on the training rows only (`GroupKFold(n_splits=5, shuffle=True)`).
- **Seed:** 42, set once as `SEED = 42` in `code/model.py` and used for the split, the folds, the random forest and the permutation importance.
- **Error metric:** mean absolute error (MAE) in kWh/person.

## 4. Models

Each model is a scikit-learn pipeline tuned with `GridSearchCV` on the same grouped folds:

| Model | Pipeline | Hyperparameters searched |
|---|---|---|
| Dummy | `DummyRegressor` (always predicts the training mean) | none |
| Polynomial regression (Week 10 method) | `StandardScaler` → `PolynomialFeatures` → `LinearRegression` | degree 1, 2, 3 |
| k-nearest neighbours | `StandardScaler` → `KNeighborsRegressor` | k = 5, 10, 20, 40, 80, 160, 320 |
| Random forest | `RandomForestRegressor` (200 trees) | max depth 4, 8, none; min samples per leaf 1, 5 |

## 5. Results

The model is chosen by cross-validation; the test set is used **once**, after all choices.

| Model | Best hyperparameters | CV MAE, mean ± sd (kWh/person) | Test MAE (kWh/person) |
|---|---|---|---|
| Dummy (training mean) | none | 21816 ± 3232 | 32281 |
| Polynomial regression | degree = 1 | 10467 ± 1140 | 22929 |
| k-nearest neighbours | k = 80 | 9633 ± 2006 | 20377 |
| **Random forest** | max depth = 4, min samples per leaf = 5 | **9566 ± 1609** | **14966** |

![Model comparison](figures/model_comparison.png)

*Figure 1. Cross-validated MAE (light bars, training countries) and test MAE (dark bars, 31 unseen countries) in kWh/person for the dummy and the three models. The random forest has the lowest test MAE, 14966 kWh/person, against 32281 for the dummy.*

**Chosen model: random forest** — the lowest cross-validation MAE. Its test MAE is 54 % lower than the dummy's. Polynomial regression chose degree 1: with seven features, the curved terms of degree 2 and 3 did not improve the cross-validated error.

The test MAE is higher than the CV MAE for every model, including the dummy, because the 31 test countries include three of the largest energy users in the data (see the residuals below).

## 6. Diagnostics of the chosen model

![Learning curve](figures/model_learning_curve.png)

*Figure 2. Training and validation MAE (kWh/person) of the random forest against the number of training rows, 5-fold cross-validation grouped by country. At 1916 rows the training MAE is 5028 kWh/person and the validation MAE 9595 kWh/person; the validation error is still falling (from 11168 kWh/person at 191 rows), so the model is limited by variance and more countries would help.*

![Residuals](figures/model_residuals.png)

*Figure 3. Residuals (true − predicted, kWh/person) of the random forest on the 595 test rows against the predicted value. The median residual is −731 kWh/person, but Trinidad and Tobago, Qatar and Bahrain are under-predicted by 91911, 71902 and 66140 kWh/person on average and cause 52 % of the total test error; without them the test MAE is 8048 kWh/person.*

![Permutation importance](figures/model_importance.png)

*Figure 4. Permutation importance on the test set: increase in test MAE (kWh/person) when one feature is shuffled, mean ± sd over 10 repeats. GDP per person dominates (17929 kWh/person), followed by the renewable share (9189) and access to clean cooking fuels (5607); year adds almost nothing (10).*

## 7. Interpretation and limitation

**Claim.** Rich countries with a low renewable share use the most energy per person, and a shallow random forest predicts this from seven indicators with a test MAE of 14966 kWh/person, 54 % lower than the dummy.

**Limitation.** The features say nothing about whether a country produces oil or gas. Fossil-fuel exporters such as Trinidad and Tobago, Qatar and Bahrain use far more energy than their GDP suggests, and the model under-predicts them strongly.

[Back to home](index.md)
