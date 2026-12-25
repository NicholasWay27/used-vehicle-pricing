# Is a city adjustment worth adding to a used-car estimate?

My STAT 300 regression project compared Honda CR-V asking prices in Baltimore and Chicago. A city coefficient of about **$349** sounded useful. I wanted to know how much closer it actually got me to the price of a listing I hadn’t seen.

Adding city to a model with year and mileage reduced pooled prediction error by only **$6**. Mileage was the clearer priority. Adding it to model year alone reduced root mean squared error (RMSE) by **$526**, or 20.7%, and helped in every fold.

![Across all five validation folds, adding mileage reduced prediction error. The change from adding city was small and varied in direction.](comparison.svg)

| Pricing rule | Pooled RMSE | Range across five folds |
|---|---:|---:|
| Training mean | $6,615 | $6,160–6,944 |
| Model year | $2,547 | $2,378–2,727 |
| Year + mileage | $2,021 | $1,832–2,359 |
| Year + mileage + city | $2,015 | $1,836–2,351 |
| Year + mileage + year × mileage | **$1,940** | $1,784–2,253 |
| Previous row + city + city × mileage | $1,934 | $1,782–2,243 |

## Which rule I’d use

I’d start with **year × mileage**. The interaction lets the mileage adjustment depend on model year and lowers RMSE to about $1,940. Adding city and its mileage interaction saves a further $6.65 using unrounded scores, with higher error in one fold. I’d test that small gain on newer listings before adding both terms.

The $349 figure answers a different question. In the additive regression, Baltimore listings averaged $349 less than Chicago listings at the same year and mileage. A difference in fitted averages can coexist with a small reduction in individual prediction errors. The data cover advertised prices in US dollars. We don’t know what buyers paid.

## How I made the comparison fair

- **Same records.** Two course files contained 300 listings per market, covering model years 2006–2023. Year, mileage and price were complete. Two pairs matched across cities on all three. Without vehicle identifiers I couldn’t verify duplicates, so I removed both sides of each pair and retained 596 listings.
- **Same folds.** I sorted the records, shuffled within city using NumPy seed 300 and assigned rows cyclically to five folds. Each model trained on four folds at a time. I pooled the held-out squared errors before taking the square root. The ranges describe variation across folds.
- **Check the exclusions.** A separate source check retained all 600 listings and kept each matching pair together. The last two models scored $1,935 and $1,928. The practical conclusion held.

These folds also informed model selection. I’d want an independent time period or market to judge the chosen model. Collection dates, listing platform, trim, condition and dealer mix are unknown. Repeat listings with changed prices could remain.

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

## My contribution

I extended my Penn State regression work with a common validation split and a check on potential duplicates. I used AI to help implement and validate the Python calculations. The repository provides fold totals. Redistribution terms for the original listings are unverified.
