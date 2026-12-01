"""
Logistic Regression model for predicting ovarian cancer.

Run from the project folder:
    venv/bin/python logistic_regression/logistic_regression.py

Everything it creates is saved in logistic_regression/results/.
It uses the same 12 features, training patients, and test patients as the
Bayesian Network in main.ipynb, so their scores can be compared.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "processed" / "oc_risk50k_selected.csv"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

TARGET = "Ovarian_Cancer_Status"
NUMERIC = ["Age", "BMI", "Parity"]

BLUE, ORANGE, INK, GRID = "#2a78d6", "#eb6834", "#333333", "#e3e3e0"

# ---------- 1. Load the data ----------
df = pd.read_csv(DATA)
features = [c for c in df.columns if c not in (TARGET, "Partition")]
yes_no = [c for c in features if c not in NUMERIC]

train = df[df["Partition"] == "Train"]
test = df[df["Partition"] == "Test"]
# The Validation patients are not used because we don't tune any settings.
X_train, y_train = train[features], train[TARGET]
X_test, y_test = test[features], test[TARGET]


def evaluate(y_true, probabilities):
    return {
        "AUROC": roc_auc_score(y_true, probabilities),
        "PR-AUC": average_precision_score(y_true, probabilities),
        "Brier Score": brier_score_loss(y_true, probabilities),
    }


# ---------- 2. Train the main model ----------
# Age, BMI and Parity are put on the same scale. The scaler learns from the
# training data only, so nothing leaks from the test set.
model = make_pipeline(
    ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("yes_no", "passthrough", yes_no),
    ]),
    LogisticRegression(max_iter=1000),
)
model.fit(X_train, y_train)

# ---------- 3. Predict each test patient's chance of cancer ----------
probabilities = model.predict_proba(X_test)[:, 1]

# ---------- 4. Fairness check: use the Bayesian Network's categories ----------
# The main model uses exact ages, but the Bayesian Network only sees age groups.
# This version uses the same groups as main.ipynb, so both get the same inputs.


def to_groups(X):
    X = X.copy()
    X["Age"] = pd.cut(X["Age"], [18, 50, 58.2, 66.2, 90],
                      labels=False, include_lowest=True)
    X["BMI"] = pd.cut(X["BMI"], [16, 22.5, 25.8, 29.5, 50],
                      labels=False, include_lowest=True)
    X["Parity"] = X["Parity"].clip(upper=4)
    return X


grouped_model = make_pipeline(
    ColumnTransformer([
        ("groups", OneHotEncoder(drop="first"), NUMERIC),
        ("yes_no", "passthrough", yes_no),
    ]),
    LogisticRegression(max_iter=1000),
)
grouped_model.fit(to_groups(X_train), y_train)
grouped_probabilities = grouped_model.predict_proba(to_groups(X_test))[:, 1]

# ---------- 5. Save the scores ----------
scores = pd.DataFrame({
    # Copied from the output of main.ipynb. Not recalculated here.
    "Bayesian Network (Model 1)": {"AUROC": 0.8296, "PR-AUC": 0.8457, "Brier Score": 0.1696},
    "Logistic Regression": evaluate(y_test, probabilities),
    "Logistic Regression (grouped inputs)": evaluate(y_test, grouped_probabilities),
}).T.rename_axis("Model")
scores.round(4).to_csv(RESULTS / "scores.csv")
print(f"Trained on {len(train):,} patients, tested on {len(test):,} patients\n")
print(scores.round(4).to_string())

# ---------- 6. Save how strongly each feature affects the prediction ----------
# Odds ratio above 1 = higher predicted odds of cancer; below 1 = lower.
# Yes/no features: yes compared with no. Age, BMI, Parity: per 1 standard
# deviation increase. Each one holds the other features fixed.
odds = pd.Series(np.exp(model[-1].coef_[0]), index=NUMERIC + yes_no,
                 name="Odds Ratio").sort_values().rename_axis("Feature")
odds.round(3).to_csv(RESULTS / "odds_ratios.csv")
print("\nOdds ratios:")
print(odds.round(2).to_string())


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK)


# ---------- 7. Chart: calibration ----------
actual, predicted = calibration_curve(y_test, probabilities, n_bins=10, strategy="uniform")
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], "--", color=ORANGE, lw=2, label="Perfect calibration")
ax.plot(predicted, actual, "o-", color=BLUE, lw=2, ms=8, label="Logistic Regression")
ax.set(title="Logistic Regression: calibration on test patients",
       xlabel="Mean predicted probability", ylabel="Fraction who had cancer")
ax.grid(color=GRID)
ax.legend(frameon=False)
clean_axes(ax)
fig.tight_layout()
fig.savefig(RESULTS / "calibration.png", dpi=300)

# ---------- 8. Chart: odds ratios ----------
labels = [f.replace("_", " ") + (" (per 1 SD)" if f in NUMERIC else "") for f in odds.index]
fig, ax = plt.subplots(figsize=(9, 6))
ax.hlines(labels, 1, odds.values, color=GRID, lw=2)
ax.scatter(odds.values, labels, s=70, zorder=3,
           color=[ORANGE if v > 1 else BLUE for v in odds])
ax.axvline(1, color=INK, lw=1)
for label, value in zip(labels, odds):
    ax.annotate(f"{value:.2f}", (value, label), xytext=(9 if value >= 1 else -9, 0),
                textcoords="offset points", va="center",
                ha="left" if value >= 1 else "right", color=INK)
ax.set_xscale("log")
ax.set_xlim(odds.min() / 1.6, odds.max() * 1.6)
ticks = [t for t in (0.25, 0.5, 1, 2, 4, 8, 16, 32) if ax.get_xlim()[0] < t < ax.get_xlim()[1]]
ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
ax.minorticks_off()
ax.set(title="Logistic Regression: which features matter?",
       xlabel="Odds ratio (log scale): left of 1 = lower odds, right of 1 = higher odds")
clean_axes(ax)
fig.tight_layout()
fig.savefig(RESULTS / "odds_ratios.png", dpi=300)

print(f"\nSaved scores and charts to {RESULTS.relative_to(HERE.parent)}/")
