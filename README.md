# Metal part lifespan prediction

Can manufacturing settings tell us how long a metal part will last? This project uses a machine learning dataset (1,000 parts, 15 recorded manufacturing variables) to predict lifespan in hours, and to flag parts that will fail before a 1,500-hour company threshold.


## What's in here

| Task | Models compared | Baseline |
|---|---|---|
| Regression: predict lifespan (hours) | Polynomial regression, neural network | Predict the mean |
| Classification: fails before 1,500 h? | SVM (RBF kernel), neural network | Always predict "defective" |

Everything runs inside scikit-learn pipelines. Numeric features are standardised and categorical features one-hot encoded inside the pipeline, so nothing from the test set leaks into training. Hyperparameters are tuned with 5-fold cross-validated grid search on the 70% training split, and each model is scored once on the 30% test split.

## Results (30% held-out test set)

**Regression**

| Model | RMSE (h) | MAE (h) | R² |
|---|---|---|---|
| Baseline (mean) | 334.0 | 279.7 | 0.000 |
| Polynomial regression (degree 2) | 157.4 | 126.3 | 0.778 |
| Neural network | 157.4 | 122.6 | 0.778 |

Both models explain roughly 78% of the variation in lifespan and typically miss by about 125 hours. They are effectively tied on this split.

![Predicted vs actual lifespan](figures/regression_predicted_vs_actual.png)

**Classification (1 = lifespan under 1,500 h)**

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Baseline (always "defective") | 0.710 | 0.710 | 1.000 | 0.830 | n/a |
| SVM (RBF) | 0.850 | 0.893 | 0.897 | 0.895 | 0.916 |
| Neural network | 0.720 | 0.722 | 0.986 | 0.833 | 0.719 |

The SVM is the clear winner. The neural network barely improves on the baseline: it labels almost every part defective, which is why its recall is so high.

![Confusion matrices](figures/classification_confusion_matrices.png)

## Things worth knowing

- **Most parts fall below the threshold.** About 71% of parts in this dataset last under 1,500 hours, so "defective" is the majority class. That is why accuracy alone is misleading here, and why precision, recall, F1 and ROC AUC are reported alongside it.
- **One split, one seed.** Small gaps between models (such as polynomial vs neural network in regression) should not be over-read. Repeated cross-validation would give a firmer comparison.
- **Possible next steps:** class weighting or SMOTE for the imbalance, gradient boosting (XGBoost or LightGBM) as a stronger tabular baseline, and Bayesian hyperparameter search.

## How to run it

1. Install Python 3.10 or later.
2. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Put `COMP1801_Dataset.csv` in the `data/` folder. The dataset is course material, so it is not included in this repository.
4. Open `notebooks/metal_lifespan_prediction.ipynb` in Jupyter and run all cells.

## Project structure

```
data/         place COMP1801_Dataset.csv here (not tracked)
notebooks/    the analysis notebook
figures/      charts used in this README
```

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter.

