"""EEE213 model page - predicting primary energy use per person from country indicators.

Run from the repository folder:  python code/model.py
Data:  data/global-data-on-sustainable-energy.csv (Kaggle, A. Tanwar, CC BY 4.0)
Prints every number shown on model.md; writes three figures to figures/.
Seed 42 is used for the test split, the CV folds, the random forest and permutation importance.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.inspection import permutation_importance

SEED = 42
TARGET = "Primary energy consumption per capita (kWh/person)"
FEATURES = {   # column in the file -> short name used in printouts and figures
    "gdp_per_capita": "GDP per person (US$)",
    "Access to electricity (% of population)": "Access to electricity (%)",
    "Access to clean fuels for cooking": "Clean cooking fuels (%)",
    "Renewable energy share in the total final energy consumption (%)": "Renewable share (%)",
    "Low-carbon electricity (% electricity)": "Low-carbon electricity (%)",
    "Latitude": "Latitude (deg)",
    "Year": "Year",
}

# ---------- load and clean (EDA decisions, see model.md) ----------
raw = pd.read_csv("data/global-data-on-sustainable-energy.csv")
print(f"file: {raw.shape[0]} rows, {raw.shape[1]} columns, "
      f"{raw['Entity'].nunique()} countries, years {raw['Year'].min()}-{raw['Year'].max()}")
print("exact duplicate rows:", raw.duplicated().sum())
missing = raw.isna().mean() * 100
print("columns with more than 50 % missing (not used):",
      ", ".join(f"{c} {p:.0f} %" for c, p in missing[missing > 50].items()))

zero = raw.loc[raw[TARGET] == 0, "Entity"].unique()
df = raw[~raw["Entity"].isin(zero)]
print(f"countries with target = 0 in every year (removed): {list(zero)}, "
      f"{len(raw) - len(df)} rows; {len(df)} rows left")
df = df[["Entity", TARGET] + list(FEATURES)].dropna()
print(f"after removing rows with a missing value: {len(df)} rows, {df['Entity'].nunique()} countries")

X = df[list(FEATURES)].to_numpy()
y = df[TARGET].to_numpy()
groups = df["Entity"].to_numpy()
print(f"target: mean {y.mean():.0f}, median {np.median(y):.0f}, max {y.max():.0f} kWh/person")

# ---------- split: whole countries go to test, so no country is in both sets ----------
train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                           .split(X, y, groups))
X_tr, y_tr, g_tr = X[train_idx], y[train_idx], groups[train_idx]
X_te, y_te, g_te = X[test_idx], y[test_idx], groups[test_idx]
print(f"\nsplit (seed {SEED}): training {len(y_tr)} rows / {len(set(g_tr))} countries, "
      f"test {len(y_te)} rows / {len(set(g_te))} countries")
print("test countries:", ", ".join(sorted(set(g_te))))

cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)   # 5 folds, grouped by country

# ---------- models: each one is a pipeline, tuned by cross-validated grid search ----------
models = {
    "Dummy (training mean)": (DummyRegressor(strategy="mean"), {}),
    "Polynomial regression": (
        make_pipeline(StandardScaler(), PolynomialFeatures(), LinearRegression()),
        {"polynomialfeatures__degree": [1, 2, 3]}),
    "k-nearest neighbours": (
        make_pipeline(StandardScaler(), KNeighborsRegressor()),
        {"kneighborsregressor__n_neighbors": [5, 10, 20, 40, 80, 160, 320]}),
    "Random forest": (
        RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
        {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5]}),
}

fitted = {}
for name, (model, grid) in models.items():
    search = GridSearchCV(model, grid, cv=cv, scoring="neg_mean_absolute_error")
    search.fit(X_tr, y_tr, groups=g_tr)          # training rows only
    i = search.best_index_
    params = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in search.best_params_.items()) or "none"
    fitted[name] = {"model": search.best_estimator_, "params": params,
                    "cv": -search.cv_results_["mean_test_score"][i],
                    "sd": search.cv_results_["std_test_score"][i]}

# the model is chosen by cross-validation, before the test set is touched
chosen = min((n for n in fitted if n != "Dummy (training mean)"), key=lambda n: fitted[n]["cv"])

# ---------- test set: used once, after all choices ----------
for f in fitted.values():
    f["test"] = mean_absolute_error(y_te, f["model"].predict(X_te))

print("\nResults (MAE in kWh/person; CV = 5-fold grouped by country on training rows; "
      "test set used once)")
print(f"{'model':24s} | {'best hyperparameters':32s} | {'CV MAE mean +- sd':17s} | test MAE")
for name, f in fitted.items():
    print(f"{name:24s} | {f['params']:32s} | {f['cv']:7.0f} +- {f['sd']:5.0f} | {f['test']:7.0f}")
print(f"\nchosen model (lowest CV MAE): {chosen}")
d_test = fitted["Dummy (training mean)"]["test"]
print(f"chosen model test MAE is {(1 - fitted[chosen]['test'] / d_test) * 100:.0f} % lower than the dummy's")

best = fitted[chosen]["model"]
pred = best.predict(X_te)
resid = y_te - pred

# ---------- diagnostic 1: learning curve (chosen model, same grouped folds) ----------
sizes, tr_scores, va_scores = learning_curve(
    best, X_tr, y_tr, groups=g_tr, cv=cv, train_sizes=np.linspace(0.1, 1.0, 6),
    scoring="neg_mean_absolute_error")
tr_mae, va_mae = -tr_scores.mean(axis=1), -va_scores.mean(axis=1)
print("\nLearning curve (chosen model): rows | training MAE | validation MAE (kWh/person)")
for s, a, b in zip(sizes, tr_mae, va_mae):
    print(f"  {s:5d} | {a:7.0f} | {b:7.0f}")

# ---------- diagnostic 2: residuals on the test set ----------
res = pd.DataFrame({"country": g_te, "resid": resid})
by_country = res.groupby("country")["resid"].mean().sort_values()
print("\nResiduals on test set (true - predicted, kWh/person):")
print(f"  median {np.median(resid):.0f}, mean {resid.mean():.0f}")
print("  largest under-predictions (mean over years):")
for c, v in by_country[::-1].head(3).items():
    print(f"    {c}: {v:.0f}")
top3 = by_country[::-1].head(3).index
share = np.abs(resid[np.isin(g_te, top3)]).sum() / np.abs(resid).sum()
print(f"  share of total absolute test error from these 3 countries: {share * 100:.0f} %")
print(f"  test MAE without these 3 countries: "
      f"{np.abs(resid[~np.isin(g_te, top3)]).mean():.0f} kWh/person")

# ---------- diagnostic 3: permutation importance on the test set ----------
imp = permutation_importance(best, X_te, y_te, scoring="neg_mean_absolute_error",
                             n_repeats=10, random_state=SEED)
order = np.argsort(imp.importances_mean)[::-1]
names = list(FEATURES.values())
print("\nPermutation importance (increase in test MAE when one feature is shuffled, 10 repeats):")
for j in order:
    print(f"  {names[j]:28s} {imp.importances_mean[j]:7.0f} +- {imp.importances_std[j]:5.0f} kWh/person")

# ---------- figures ----------
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#888888"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")


fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
labels = ["Dummy (mean)", "Polynomial regression", "k-nearest neighbours", "Random forest"]
tests = [f["test"] for f in fitted.values()]
cvs = [f["cv"] for f in fitted.values()]
ypos = np.arange(len(labels))[::-1]
ax.barh(ypos + 0.18, cvs, height=0.34, color="#9FB7CF")
ax.barh(ypos - 0.18, tests, height=0.34, color=["#888888", "#003B6F", "#003B6F", "#005F6A"])
for y0, v in zip(ypos, tests):
    ax.text(v + 400, y0 - 0.18, f"{v:.0f}", va="center", fontsize=10)
ax.set_yticks(ypos)
ax.set_yticklabels(labels)
ax.set_xlim(0, max(tests) * 1.15)
ax.set_xlabel("Mean absolute error (kWh/person) - shorter is better")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#9FB7CF", label="CV MAE (training)"),
                   Patch(color="#003B6F", label="Test MAE (31 unseen countries)"),
                   Patch(color="#005F6A", label="Chosen model (test)")],
          frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/model_comparison.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
ax.plot(sizes, tr_mae, marker="o", ms=8, lw=2, color=BLUE, label="Training MAE")
ax.plot(sizes, va_mae, marker="o", ms=8, lw=2, color=ORANGE, label="Validation MAE (5-fold, by country)")
ax.set_xlabel("Training rows used")
ax.set_ylabel("Mean absolute error (kWh/person)")
ax.legend(frameon=False)
style(ax)
fig.tight_layout()
fig.savefig("figures/model_learning_curve.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
m = np.isin(g_te, top3)
ax.scatter(pred[~m], resid[~m], s=14, color=BLUE, alpha=0.6, linewidths=0,
           label="Other 28 test countries")
ax.scatter(pred[m], resid[m], s=18, color=ORANGE, linewidths=0,
           label=", ".join(top3) + " (largest errors)")
ax.axhline(0, color=GRAY, lw=1)
ax.legend(frameon=False, loc="lower left", fontsize=9)
ax.set_xlabel("Predicted primary energy use (kWh/person)")
ax.set_ylabel("Residual, true - predicted (kWh/person)")
style(ax)
fig.tight_layout()
fig.savefig("figures/model_residuals.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
ax.barh([names[j] for j in order][::-1], imp.importances_mean[order][::-1],
        xerr=imp.importances_std[order][::-1], color=BLUE, height=0.6, ecolor=GRAY)
ax.set_xlabel("Increase in test MAE when shuffled (kWh/person)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/model_importance.png")
plt.close(fig)
print("\nfigures saved: figures/model_comparison.png, model_learning_curve.png, model_residuals.png, model_importance.png")
