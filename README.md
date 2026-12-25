# What improves a used Honda CR-V price estimate?

If a pricing team already knows model year, how much does it gain from collecting mileage and city?

**Prioritize mileage.** Across 596 listings, adding mileage cut held-out root mean squared error (RMSE) by $526, or 20.7%. Adding city to that model lowered pooled RMSE by another $6 and raised error in two of five folds.

![Across all five validation folds, adding mileage reduced prediction error. The change from adding city was small and varied in direction.](comparison.svg)

| Pricing rule | Pooled RMSE | Range across five folds |
|---|---:|---:|
| Training mean | $6,615 | $6,160–6,944 |
| Model year | $2,547 | $2,378–2,727 |
| Year + mileage | $2,021 | $1,832–2,359 |
| Year + mileage + city | $2,015 | $1,836–2,351 |
| Year + mileage + year × mileage | **$1,940** | $1,784–2,253 |
| Previous row + city + city × mileage | $1,934 | $1,782–2,243 |

I would start with the **year × mileage model**. It allows the mileage adjustment to vary by model year. Adding the two city terms lowered pooled RMSE by only $6.65 and increased error in one fold. The small difference warrants a test on newer listings before using city in a pricing workflow. These are advertised prices in US dollars. Actual transaction prices could differ.

## Why a city coefficient can be misleading

The additive regression estimates a $349 lower asking price in Baltimore than in Chicago at the same model year and mileage. That is close to the roughly $347 gap reported in the earlier course analysis. The coefficient measures an adjusted difference between markets. The $6 change in prediction error answers a separate question about estimating an individual listing. Neither establishes a causal city effect.

## Sample and validation

- Two STAT 300 course files contained 300 Baltimore and 300 Chicago CR-V listings, model years 2006–2023. The listing site, collection dates and redistribution terms for this sample remain unverified. A separate age-only study used a different sample and is excluded.
- Year, price and mileage were complete. Two pairs matched across markets on all three fields. Without vehicle identifiers their identity is uncertain. Dropping both sides left 298 observations per market with unique year and mileage combinations.
- Every model uses the same five held-out folds, balanced by city. Records are sorted, shuffled within market with NumPy seed 300 and assigned cyclically. Each fit uses only the other four folds. RMSE pools squared dollar errors over all held-out observations. The fold ranges show split variability and are not confidence intervals.
- A local sensitivity check kept all 600 observations with each matched pair assigned together. The final two models scored $1,935 and $1,928, respectively. This check requires source access.
- Model comparison and selection use the same folds. Performance of the selected rule needs independent validation. Repeated vehicles with changed prices or mileage may remain. Trim, condition, dealer mix and timing are unavailable. These estimates cover two sampled markets and cannot establish current values or accuracy elsewhere.

## Reproduce the main table

Tested with Python 3.12.4 and NumPy 2.5.5. From the repository root in PowerShell, use an isolated environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe pricing.py
```

The last command rebuilds [scores.csv](scores.csv) and prints the additive city adjustment. Tests compare the saved scores with the rebuild and verify all six regression calculations against direct least-squares predictions on synthetic records.

### How to check the estimates without the listings

[fold_totals.csv](fold_totals.csv) contains one row per fold. Each double-underscore column sums the product of two variables. The variables are a constant, 2023 minus model year, thousands of miles, a Baltimore indicator, the two mileage interactions and thousands of dollars. Centering year at 2023 avoids needing a listing date.

[pricing.py](pricing.py) adds the four training matrices and solves the ordinary least-squares equations. For the held-out matrix, multiplying on both sides by the vector of negative coefficients and a final one gives the sum of squared residuals. Taking its pooled square root after dividing by count and multiplying by 1,000 gives dollar RMSE. The included totals support these calculations. They cannot recover individual residual plots or support new splits.

### Optional source audit

Only analysts with authorized access to both original files can repeat the input checks. Run `python prepare.py BALTIMORE.csv CHICAGO.csv check.csv` in the activated environment with paths to files stored outside the repository. Each file must contain `year,price,mileage` in that order, with price and mileage in thousands. Use a fresh output path. The script compares all 30 fold errors with direct row-level predictions, reports the sensitivity check and writes the five aggregate rows. Compare the result with `fold_totals.csv`.

## Contribution and reuse

I studied CR-V prices in a Penn State STAT 300 regression project. This portfolio version uses a new Python implementation with AI assistance for development and validation. The comparison on common folds and the duplicate sensitivity check extend the original work. The course submission, assignment text and individual listings are excluded. No redistribution license for the underlying listings is asserted.
