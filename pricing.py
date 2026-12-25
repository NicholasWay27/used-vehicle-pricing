"""Fit and score pricing models using aggregate cross-products only."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FEATURES = ["constant", "year_gap", "miles_k", "baltimore", "gap_miles", "city_miles", "price_k"]
UPPER = np.triu_indices(len(FEATURES))
HEADER = ["fold"] + [f"{FEATURES[i]}__{FEATURES[j]}" for i, j in zip(*UPPER)]
MODELS = {
    "Mean price": [0],
    "Model year": [0, 1],
    "Year + mileage": [0, 1, 2],
    "Year + mileage + city": [0, 1, 2, 3],
    "Year by mileage": [0, 1, 2, 4],
    "Both interactions with city": [0, 1, 2, 3, 4, 5],
}


def read_totals(path):
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source)
        if next(rows) != HEADER:
            raise ValueError("Unexpected columns")
        values = np.asarray(list(rows), dtype=float)
    if values.shape != (5, len(HEADER)) or not np.isfinite(values).all():
        raise ValueError("Expected five complete folds")
    if not np.array_equal(values[:, 0], np.arange(1, 6)):
        raise ValueError("Unexpected fold identifiers")
    totals = np.zeros((5, len(FEATURES), len(FEATURES)))
    totals[:, UPPER[0], UPPER[1]] = values[:, 1:]
    totals[:, UPPER[1], UPPER[0]] = values[:, 1:]
    counts = np.array([60, 60, 60, 59, 59])
    if not np.array_equal(totals[:, 0, 0], 2 * counts) or not np.array_equal(totals[:, 0, 3], counts):
        raise ValueError("Expected 298 observations per city across balanced folds")
    if not np.array_equal(totals[:, 3, 3], totals[:, 0, 3]):
        raise ValueError("Invalid market indicator")
    if np.any(np.linalg.eigvalsh(totals) <= 0):
        raise ValueError("Expected full-rank cross-products")
    return totals


def coefficients(train, columns):
    return np.linalg.solve(train[np.ix_(columns, columns)], train[columns, -1])


def score(totals, columns):
    squared = []
    for fold, test in enumerate(totals):
        train = np.delete(totals, fold, axis=0).sum(axis=0)
        beta = coefficients(train, columns)
        # The residual is the dot product of each augmented row and weights.
        weights = np.zeros(len(FEATURES))
        weights[columns], weights[-1] = -beta, 1
        squared.append(weights @ test @ weights)
    counts = totals[:, 0, 0]
    pooled = 1000 * np.sqrt(sum(squared) / counts.sum())
    by_fold = 1000 * np.sqrt(np.array(squared) / counts)
    return pooled, by_fold


def report(totals):
    rows = [["model", "pooled_rmse_usd", *[f"fold_{i}_usd" for i in range(1, 6)]]]
    for name, columns in MODELS.items():
        pooled, folds = score(totals, columns)
        rows.append([name, *[f"{value:.2f}" for value in [pooled, *folds]]])
    return rows


if __name__ == "__main__":
    data = read_totals(ROOT / "fold_totals.csv")
    table = report(data)
    from chart import figure
    models = [score(data, columns) for columns in ([0, 1], [0, 1, 2], [0, 1, 2, 3])]
    (ROOT / "comparison.svg").write_text(figure(models), encoding="utf8", newline="\n")
    with (ROOT / "scores.csv").open("w", encoding="utf-8", newline="") as dest:
        csv.writer(dest, lineterminator="\n").writerows(table)
    for name, pooled, *folds in table[1:]:
        print(f"{name:25} ${pooled} RMSE")
    city = 1000 * coefficients(data.sum(axis=0), [0, 1, 2, 3])[3]
    print(f"Full additive fit, Baltimore minus Chicago: {city:.2f} USD")
