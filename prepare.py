"""Optional local preparation for the original two files. No row data is saved."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

import numpy as np

from pricing import HEADER, MODELS, UPPER, score


def read_market(path, city):
    records = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader) != ["year", "price", "mileage"]:
            raise ValueError("Expected year,price,mileage")
        for year, price, mileage in reader:
            gap = 2023 - int(year)
            price, miles = Decimal(price), Decimal(mileage)
            if not (0 <= gap <= 17 and 0 < price < 100 and 0 <= miles < 300):
                raise ValueError("Check model year and thousands units")
            records.append((1, gap, miles, city, gap * miles, city * miles, price))
    if len(records) != 300:
        raise ValueError("Expected 300 complete rows per market")
    if len({(row[1], row[2]) for row in records}) != len(records):
        raise ValueError("Repeated year and mileage within a market")
    return sorted(records)


def split(baltimore, chicago):
    rng = np.random.default_rng(300)
    bins = [[] for _ in range(5)]
    def key(row):
        return row[1], row[2], row[-1]

    shared = set(map(key, baltimore)) & set(map(key, chicago))
    if len(shared) != 2:
        raise ValueError("Expected two exact cross-market matches")
    matched = [[], []]
    keys = set()
    for market in [baltimore, chicago]:
        cleaned = [row for row in market if key(row) not in shared]
        for pos, pair in enumerate(sorted(shared)):
            matched[pos].append(next(row for row in market if key(row) == pair))
        for index, row in enumerate(rng.permutation(np.asarray(cleaned, dtype=object))):
            predictor_pair = (row[1], row[2])
            if predictor_pair in keys:
                raise ValueError("Repeated year and mileage pair. Review splits.")
            keys.add(predictor_pair)
            bins[index % 5].append(row)
    return [np.asarray(group, dtype=object) for group in bins], matched


def verify(folds, totals):
    # Check aggregate calculations against predictions on individual records.
    for columns in MODELS.values():
        direct = []
        for idx, test in enumerate(folds):
            train = np.concatenate(folds[:idx] + folds[idx+1:])
            beta = np.linalg.lstsq(train[:, columns], train[:, -1], rcond=None)[0]
            residual = test[:, -1] - test[:, columns] @ beta
            direct.append(1000 * np.sqrt(np.mean(residual ** 2)))
        pooled, errors = score(totals, columns)
        np.testing.assert_allclose(errors, direct, rtol=1e-8)
        expected = np.average(np.square(direct), weights=list(map(len, folds)))
        np.testing.assert_allclose(pooled, np.sqrt(expected), rtol=1e-8)


def prepare(baltimore, chicago, output):
    folds, matched = split(read_market(baltimore, 1), read_market(chicago, 0))
    totals = np.stack([fold.T @ fold for fold in folds])
    verify([fold.astype(float) for fold in folds], totals.astype(float))
    sensitivity = totals.copy()
    for idx, pair in enumerate(matched, start=3):
        rows = np.asarray(pair, dtype=object)
        sensitivity[idx] += rows.T @ rows
    for name, columns in MODELS.items():
        value = score(sensitivity.astype(float), columns)[0]
        print(f"All 600, matched records grouped, {name}: ${value:.2f}")
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        for index, matrix in enumerate(totals, start=1):
            writer.writerow([index, *matrix[UPPER]])
    print("596 retained, 596 distinct year/mileage pairs. All 30 fold scores verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["baltimore", "chicago", "output"]:
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    prepare(args.baltimore, args.chicago, args.output)
