# Insurance Customer Response Prediction

Predicts which existing health-insurance customers will be interested in a **vehicle insurance** cross-sell offer.
Binary classification on an imbalanced dataset (~12% positive).

**Tech:** Python, pandas, scikit-learn, XGBoost, imbalanced-learn (SMOTE), matplotlib/seaborn

## Dataset
- `train.csv`: 381,109 customers, 12 columns incl. target `Response` (1 = interested)
- `test.csv`: 127,037 customers (no target)
- Features: Gender, Age, Driving_License, Region_Code, Previously_Insured, Vehicle_Age, Vehicle_Damage,
  Annual_Premium, Policy_Sales_Channel, Vintage
- No missing values or duplicates. Only 12.3% of customers responded positively.

## Key EDA findings
- Customers with **past vehicle damage** respond at 23.8% vs 0.5% without.
- **Previously insured** customers almost never respond (0.09% vs 22.5%).
- Response rises with **vehicle age** (4.4% for <1 yr, 17.4% for 1-2 yrs, 29.4% for >2 yrs).
- Response peaks at ages 35-45 and falls on both sides (non-linear).
- `Driving_License` (99.8% = 1) and `Vintage` carry little signal; `Annual_Premium` is heavily right-skewed.

## Approach
1. **Preprocessing:** encode categoricals, log-transform `Annual_Premium`, drop `id` / `Driving_License`.
2. **Split:** stratified 80/20 train/validation.
3. **Imbalance:** compared class weighting vs **SMOTENC** (applied inside the pipeline, training data only).
4. **Models:** Logistic Regression, Random Forest, XGBoost.
5. **Metrics:** ROC-AUC, PR-AUC, precision, recall, F1 at a tuned threshold (accuracy is misleading at an 88% baseline).

## Results
Evaluated on a stratified 20% hold-out set (76,222 customers). Thresholds were tuned per model to maximise F1.

| Model | SMOTE | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **XGBoost** | No | **0.8563** | **0.3647** | 0.3273 | 0.7618 | **0.4579** |
| Random Forest | No | 0.8495 | 0.3472 | 0.3203 | 0.7493 | 0.4488 |
| XGBoost | Yes | 0.8492 | 0.3532 | 0.3142 | 0.7551 | 0.4437 |
| Random Forest | Yes | 0.8436 | 0.3365 | 0.3021 | 0.7931 | 0.4376 |
| Logistic Regression | No | 0.8342 | 0.3181 | 0.3033 | 0.7629 | 0.4341 |
| Logistic Regression | Yes | 0.8337 | 0.3199 | 0.3086 | 0.7203 | 0.4321 |

**Best model:** XGBoost with class weighting (`scale_pos_weight`), ROC-AUC 0.856, catching ~76% of interested customers.

### Conclusions
- **XGBoost performed best** on every headline metric, though only slightly ahead of Random Forest. The three models are close because a few strong features (vehicle damage, previous insurance, vehicle age) drive most of the signal.
- **SMOTE did not help.** For all three models, ROC-AUC was equal or lower with SMOTE than with class weighting (e.g. XGBoost 0.8563 to 0.8492). Class weighting was simpler, faster to train and more accurate here.
- **Precision is modest (about 0.33) by design.** With only 12% positives, tuning for F1 favours high recall (~76%), meaning the model finds most interested customers at the cost of more false positives. A business could raise the threshold if calls are expensive.
- Accuracy was not used as a metric: always predicting "not interested" already scores ~88%.

## Project structure
```
Data/                     train.csv, test.csv (not tracked)
Notebook/Model/
    01_Data_Understanding.ipynb
    02_Modeling_and_Evaluation.ipynb
requirements.txt
```

## Run it
```
pip install -r requirements.txt
jupyter notebook
```
Run notebook 01, then 02. Predictions are written to `Data/submission.csv`.

## Business takeaway
Focus sales calls on customers with past vehicle damage who are not currently insured, especially with older vehicles.
