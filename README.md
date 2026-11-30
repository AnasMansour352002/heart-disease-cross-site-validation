# Does a heart-disease classifier transfer between hospitals? Leave-one-site-out validation on the UCI Heart Disease data

A small validation study. The UCI Heart Disease dataset combines four sites (Cleveland, Hungarian Institute of Cardiology, University Hospital Zurich/Basel for Switzerland, VA Long Beach). Most tutorials use only the 303-row Cleveland file. Here a simple logistic regression is trained on three sites and tested on the fourth, to see how discrimination and calibration change when the model meets a new population.

This is an educational analysis of old, public, de-identified data. It is not a clinical tool and says nothing about current practice.

## Question
How well does a model trained on three sites discriminate and calibrate at an unseen site, and how much of the drop is a shift in baseline risk (fixable by updating the intercept) versus a real loss of discrimination?

## Data
UCI Machine Learning Repository, Heart Disease (Detrano et al., 1989): https://archive.ics.uci.edu/dataset/45/heart+disease . 920 patients in total. Outcome: any angiographic disease (original `num` > 0). Predictors: age, sex, asymptomatic chest pain, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise angina, ST depression. `ca`, `thal` and `slope` are left out because they are mostly missing outside Cleveland. Cholesterol equal to 0 is treated as missing. The script downloads the data itself.

Manual download (optional): get https://archive.ics.uci.edu/static/public/45/heart+disease.zip (or use the "Download" button on the UCI page above), unzip into this folder, and keep these four files: `processed.cleveland.data`, `processed.hungarian.data`, `processed.switzerland.data`, `processed.va.data`. Each is a comma-separated file with 14 columns and `?` for missing values, as described in `heart-disease.names`. The data are the original public, de-identified UCI files and are not stored in this repository.

## Methods
- Logistic regression (median imputation, standardized predictors), trained on three sites, tested on the fourth, repeated for each site.
- Discrimination: AUC with a 95% bootstrap CI (1,000 resamples).
- Calibration: calibration slope and calibration-in-the-large (intercept) on the held-out site, plus calibration by risk quintile.
- Brier score before and after an intercept update. The update uses the held-out site's own outcomes, so it shows how much of the error is baseline risk shift. It is not something a real deployment could do without local outcome data.
- Predictors with no data at a held-out site (cholesterol in Switzerland) are dropped for that fold.

## Results
| Held-out site | n | Disease prevalence | AUC (95% CI) | Calibration slope | Calibration-in-the-large | Brier | Brier after intercept update |
|---|---|---|---|---|---|---|---|
| Cleveland | 303 | 0.46 | 0.879 (0.839-0.917) | 1.10 | -0.40 | 0.145 | 0.139 |
| Hungarian | 294 | 0.36 | 0.886 (0.841-0.923) | 1.03 | -1.01 | 0.151 | 0.123 |
| Switzerland | 123 | 0.93 | 0.727 (0.489-0.936) | 0.63 | 2.82 | 0.190 | 0.056 |
| VA Long Beach | 200 | 0.74 | 0.751 (0.665-0.826) | 0.57 | 0.17 | 0.169 | 0.167 |

![results](transfer_results.png)

What the numbers say:
- Discrimination was good at Cleveland and Hungarian (AUC about 0.88) and clearly lower at VA Long Beach (0.75). Switzerland's AUC is imprecise (CI 0.49 to 0.94) because it has only 123 patients and about 7% without disease.
- Baseline risk differs a lot between sites (prevalence 36% to 93%). In Switzerland the miscalibration is mostly a risk shift: an intercept update cut the Brier score from 0.190 to 0.056. At VA Long Beach it is not: slopes of about 0.6 show the model's predictions are too extreme, and the intercept update barely helps.
- Calibration slopes below 1 at two sites mean predictions would overstate differences in risk there.

## Limitations
- Data are from the 1980s, from four small, selected, referred populations. Missingness differs a lot by site (up to 100% for cholesterol in Switzerland and about 28% for several predictors at VA Long Beach).
- Median imputation and a single model type. Results for a small test site (Switzerland) are imprecise.
- The intercept update uses test-site outcomes, so it is an illustration only.
- Not externally validated against modern data, no decision analysis, no clinical use.

## Reproduce
`pip install pandas numpy scikit-learn statsmodels matplotlib`, then `python transfer.py`. Outputs: `leave_one_site_out_results.csv`, `transfer_results.png`, console summary in `results.txt`.

## Credit
Data: Detrano R, et al. International application of a new probability algorithm for the diagnosis of coronary artery disease. Am J Cardiol 1989. Donors and repository: UCI Machine Learning Repository. Analysis by Anas Mansour.
