# Netflix Churn Prediction

Will a customer stay or cancel? Enter one customer's details, or upload a CSV
of many customers and get a prediction for every one of them.

![One customer](assets/netflix_gui_text.png)
![CSV upload](assets/netflix_gui_file.png)

## What the user does

1. **One customer (text):** fill in age, tenure, monthly/total charges, gender,
   contract type, tech support and internet service → the AI answers
   *Will stay / Will cancel* with a churn probability and risk level.
2. **Many customers (file):** upload a CSV with the same columns → a table with
   churn probability, prediction and risk for every customer.

## Run it

```bash
pip install -r requirements.txt
python app.py        # Gradio GUI, two tabs
python churn.py      # metrics + one example in the terminal
python tests/test_churn.py
```

A ready sample file is in `data/sample_customers.csv`.

## Honest results

The original Colab notebook generated a **fully synthetic** dataset (1,000
customers) where the `Churn` label was drawn at random (70/30), independent of
every feature. There is no real signal in that data, so no model can beat
chance by much — and this repo says so instead of dressing the numbers up.

Test set (200 customers, stratified split, seed 42), churn class:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.490 | 0.267 | 0.528 | 0.354 | 0.488 |
| KNN | 0.680 | 0.280 | 0.132 | 0.180 | 0.527 |
| Hist Gradient Boosting | 0.680 | 0.261 | 0.113 | 0.158 | 0.485 |
| Random Forest (balanced) | 0.720 | 0.200 | 0.019 | 0.035 | 0.516 |
| Random Forest | 0.720 | 0.200 | 0.019 | 0.035 | 0.538 |
| SVM (balanced) | 0.735 | 0.000 | 0.000 | 0.000 | 0.450 |
| SVM | 0.735 | 0.000 | 0.000 | 0.000 | 0.503 |

What was fixed vs. the notebook: proper one-hot encoding instead of label
encoding, median imputation inside the pipeline (no leakage), class-balanced
variants, and choosing the serving model by churn F1 instead of accuracy
(accuracy rewards predicting "stay" for everyone). The balanced logistic
regression actually flags churners (recall 0.53) at the cost of accuracy.

The reusable value is the pipeline + GUI: point `ChurnPredictor` at a real
churn CSV with the same columns and it works unchanged.

## Files

- `churn.py` — data, models, evaluation, single + batch prediction
- `app.py` — Gradio GUI (text tab + CSV tab)
- `Netflix_Churn_Prediction.ipynb` — clean notebook
- `data/sample_customers.csv` — 6-customer sample for the upload tab
- `results/` — metrics and sample predictions from the verified run
- `tests/test_churn.py` — 4 tests, all passing
