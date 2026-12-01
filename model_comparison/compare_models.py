"""
Makes presentation charts comparing Bayesian Network 1 and Logistic Regression.

Run from the project folder:
    venv/bin/python model_comparison/compare_models.py

Everything it creates is saved in model_comparison/results/.

The Bayesian Network 1 predictions are recalculated here without pgmpy. They use
the same connections, groups and smoothing as main.ipynb, and the script stops
if the scores don't match the notebook's.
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
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "processed" / "oc_risk50k_selected.csv"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

TARGET = "Ovarian_Cancer_Status"
NUMERIC = ["Age", "BMI", "Parity"]
CUTOFF = 0.5  # predict "cancer" when the probability is at least this high
BLUE, ORANGE, INK, GRID = "#2a78d6", "#eb6834", "#333333", "#e3e3e0"

df = pd.read_csv(DATA)
features = [c for c in df.columns if c not in (TARGET, "Partition")]
train = df[df["Partition"] == "Train"]
test = df[df["Partition"] == "Test"]
y_test = test[TARGET]


# ---------- Bayesian Network 1: cancer is connected to every feature ----------
def to_groups(data):
    data = data.copy()
    data["Age"] = pd.cut(data["Age"], [18, 50, 58.2, 66.2, 90],
                         labels=False, include_lowest=True)
    data["BMI"] = pd.cut(data["BMI"], [16, 22.5, 25.8, 29.5, 50],
                         labels=False, include_lowest=True)
    data["Parity"] = data["Parity"].clip(upper=4)
    return data


def bayesian_network_1(train, test, smoothing=5):
    train, test = to_groups(train), to_groups(test)
    class_counts = train[TARGET].value_counts().sort_index() + smoothing / 2
    log_scores = np.tile(np.log(class_counts / class_counts.sum()), (len(test), 1))
    for feature in features:
        counts = pd.crosstab(train[feature], train[TARGET])
        counts = counts + smoothing / counts.size  # BDeu smoothing
        probability_table = counts / counts.sum()
        log_scores += np.log(probability_table.loc[test[feature]].values)
    return 1 / (1 + np.exp(log_scores[:, 0] - log_scores[:, 1]))


# ---------- Logistic Regression: same as logistic_regression.py ----------
def logistic_regression(train, test):
    yes_no = [f for f in features if f not in NUMERIC]
    model = make_pipeline(
        ColumnTransformer([("numeric", StandardScaler(), NUMERIC),
                           ("yes_no", "passthrough", yes_no)]),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train[features], train[TARGET])
    return model.predict_proba(test[features])[:, 1]


predictions = {
    "Bayesian Network 1": bayesian_network_1(train, test),
    "Logistic Regression": logistic_regression(train, test),
}

# ---------- Scores ----------
rows = {}
matrices = {}
for name, p in predictions.items():
    matrices[name] = confusion_matrix(y_test, p >= CUTOFF)
    tn, fp, fn, tp = matrices[name].ravel()
    rows[name] = {
        "AUROC": roc_auc_score(y_test, p),
        "PR-AUC": average_precision_score(y_test, p),
        "Brier Score": brier_score_loss(y_test, p),
        "Accuracy": (tp + tn) / len(y_test),
        "Recall": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Precision": tp / (tp + fp),
    }
scores = pd.DataFrame(rows).T.rename_axis("Model").round(4)

notebook_scores = [0.8296, 0.8457, 0.1696]  # AUROC, PR-AUC, Brier in main.ipynb
recalculated = scores.loc["Bayesian Network 1", ["AUROC", "PR-AUC", "Brier Score"]]
if not np.allclose(recalculated, notebook_scores, atol=1e-4):
    raise SystemExit("Bayesian Network 1 no longer matches main.ipynb's scores.")

scores.to_csv(RESULTS / "scores.csv")
print(scores.T.to_string())

# ---------- Chart: confusion matrices ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
vmax = max(m.max() for m in matrices.values())
meaning = [["Correct: no cancer", "False alarm"], ["Missed cancer", "Cancer found"]]
for ax, (name, matrix) in zip(axes, matrices.items()):
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
    for r in range(2):
        for c in range(2):
            color = "white" if matrix[r, c] > vmax * 0.6 else INK
            ax.text(c, r - 0.08, f"{matrix[r, c]:,}", ha="center", va="center",
                    fontsize=22, fontweight="bold", color=color)
            ax.text(c, r + 0.2, meaning[r][c], ha="center", va="center",
                    fontsize=11, color=color)
    ax.set_title(name, fontsize=14)
    ax.set_xticks([0, 1], ["No cancer", "Cancer"])
    ax.set_yticks([0, 1], ["No cancer", "Cancer"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.tick_params(length=0, colors=INK)
    ax.spines[:].set_visible(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
fig.suptitle(f"Results for {len(y_test):,} test patients ({CUTOFF:.0%} cutoff)", fontsize=15)
fig.tight_layout()
fig.savefig(RESULTS / "confusion_matrices.png", dpi=300)

# ---------- Chart: calibration for both models ----------
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], "--", color=INK, lw=1.5, label="Perfect calibration")
for (name, p), color, marker in zip(predictions.items(), [ORANGE, BLUE], ["s", "o"]):
    actual, predicted = calibration_curve(y_test, p, n_bins=10, strategy="uniform")
    ax.plot(predicted, actual, marker=marker, color=color, lw=2, ms=8, label=name)
ax.set(title="Can we trust the predicted probabilities?",
       xlabel="Mean predicted probability", ylabel="Fraction who had cancer")
ax.grid(color=GRID)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(RESULTS / "calibration_comparison.png", dpi=300)

print(f"\nSaved scores and charts to {RESULTS.relative_to(HERE.parent)}/")
