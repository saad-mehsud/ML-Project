# Stroke Prediction - Machine Learning Project

This project reproduces the machine-learning work from **"Evaluating machine learning models for stroke prediction based on clinical variables"** by Akinwumi et al., *Frontiers in Neurology* 16:1668420 (2025).

The primary notebook, `stroke_prediction_reproduction.ipynb`, implements only Sections 3 and 4 of the paper: preprocessing, model training, cross-validation, test-set evaluation, and the reproduction of relevant figures and Table 2.

## Team

| Name | Registration |
| --- | --- |
| Muhammad Saad | SP24-BSE-081 |
| Hanan Ahmed | SP24-BSE-037 |

## Project Status

The reproduction is complete and includes two controlled experiments:

- **Experiment A:** Random Over-Sampling is applied inside the training pipeline, matching the method described in the paper.
- **Experiment B:** The models are trained without resampling, matching the class balance pattern in the paper's published results.

The comparison shows that the published accuracy and confusion-matrix values are more consistent with Experiment B, while the over-sampling method described in the paper corresponds to Experiment A. The notebook does not claim to resolve this inconsistency beyond the evidence shown.

## Dataset

The project uses `healthcare-dataset-stroke-data.csv`, the Kaggle Stroke Prediction Dataset:

- 5,110 rows
- 12 original columns
- 249 stroke cases (4.9%)
- 4,861 non-stroke cases (95.1%)
- 201 missing `bmi` values

The `id` column is removed because it is only an identifier and not a predictor.

### Features

- `gender`
- `age`
- `hypertension`
- `heart_disease`
- `ever_married`
- `work_type`
- `Residence_type`
- `avg_glucose_level`
- `bmi`
- `smoking_status`

### Target

- `0`: no stroke
- `1`: stroke

## Reproduction Workflow

1. Load the CSV data and confirm the data shape and class distribution.
2. Remove the unique `id` column.
3. Encode the five categorical text columns with `LabelEncoder`.
4. Use mean imputation for missing `bmi` values.
5. Scale all features to the `[0, 1]` range with `MinMaxScaler`.
6. Split the data 80/20 with a stratified, reproducible split.
7. Run stratified 5-fold cross-validation on the training data.
8. Evaluate the final models on the untouched test set.
9. Compare oversampled and unresampled experiments.

Imputation, scaling, and over-sampling are performed inside pipelines. This prevents test and cross-validation information from leaking into model training.

## Models

The notebook evaluates the five algorithms named in the paper:

- Logistic Regression
- Random Forest
- Gradient Boosting
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

The paper does not publish its hyperparameter search grid or selected values, so the reproduction uses scikit-learn defaults. `LogisticRegression` uses `max_iter=1000` for convergence, and a fixed seed of `42` makes the run reproducible.

## Evaluation

For each experiment, the notebook reports:

- Stratified 5-fold cross-validation accuracy
- Cross-validation ROC-AUC
- Test accuracy
- Precision
- Recall
- F1-score
- Specificity
- Test ROC-AUC
- True negatives, false positives, false negatives, and true positives

The held-out test set contains 1,022 rows and 50 stroke cases, preserving the original class imbalance.

## Latest Reproduction Results

### Experiment A: With Random Over-Sampling

| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1 | Test AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7373 | 0.7466 | 0.1384 | 0.8000 | 0.2360 | 0.8392 |
| Random Forest | 0.9445 | 0.9452 | 0.2500 | 0.0600 | 0.0968 | 0.7958 |
| Gradient Boosting | 0.7960 | 0.7867 | 0.1471 | 0.7000 | 0.2431 | 0.8128 |
| SVM | 0.7363 | 0.7319 | 0.1216 | 0.7200 | 0.2081 | 0.7896 |
| KNN | 0.8554 | 0.8591 | 0.1385 | 0.3600 | 0.2000 | 0.6150 |

### Experiment B: No Resampling

| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1 | Test AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9513 | 0.9511 | 0.0000 | 0.0000 | 0.0000 | 0.8387 |
| Random Forest | 0.9499 | 0.9491 | 0.2500 | 0.0200 | 0.0370 | 0.7984 |
| Gradient Boosting | 0.9503 | 0.9511 | 0.5000 | 0.0400 | 0.0741 | 0.8209 |
| SVM | 0.9513 | 0.9511 | 0.0000 | 0.0000 | 0.0000 | 0.6302 |
| KNN | 0.9484 | 0.9472 | 0.1667 | 0.0200 | 0.0357 | 0.6119 |

In Experiment B, Logistic Regression and SVM predict no stroke cases, both achieving 95.11% test accuracy because non-stroke patients account for 95.1% of the test set. This demonstrates why accuracy alone is misleading for the rare stroke class.

## Figures Reproduced

The notebook reproduces:

- Figure 1: class balance before and after Random Over-Sampling
- Figure 2: accuracy, precision, recall, F1, and ROC-AUC comparisons
- Figure 3: ROC curves for all five models
- Figure 4: test-set confusion matrices
- Figure 5a: Random Forest feature importance
- Figure 5b: Pearson correlation matrix
- Table 2: model performance and confusion-matrix comparisons

An additional Random Forest check uses `max_depth=5`. It better matches the paper's reported feature ranking, but it does not reproduce the paper's Random Forest ROC-AUC. This illustrates that the paper's unspecified tuning choices cannot be reproduced exactly.

## Key Findings

- Accuracy is consistently around 94-95% for all models, but is dominated by the majority class.
- Recall is close to zero for models trained on the original imbalanced data.
- ROC-AUC provides more meaningful separation: Logistic Regression performs around 0.84, followed by Gradient Boosting around 0.82 and Random Forest around 0.80.
- A model that always predicts no stroke can achieve 972/1022 = 95.11% accuracy.
- Age, average glucose level, and BMI are reported as the most important predictors.
- The paper's conclusion that Gradient Boosting is safer because it identifies one stroke case should be interpreted cautiously: that is only one additional prediction out of 50 stroke cases.

## Requirements

- Python
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- imbalanced-learn
- Jupyter Notebook or JupyterLab

Install the dependencies with:

```bash
pip install scikit-learn imbalanced-learn pandas numpy matplotlib seaborn jupyter
```

## Running the Project

1. Clone or download this repository.
2. Place `healthcare-dataset-stroke-data.csv` in the repository root.
3. Install the required Python packages.
4. Open `stroke_prediction_reproduction.ipynb` in Jupyter Notebook or JupyterLab.
5. Run the notebook from top to bottom.

The notebook looks for the CSV in its current directory, so no absolute dataset path is required.

## Files

- `stroke_prediction_reproduction.ipynb` - Complete paper reproduction and comparison experiments.
- `stroke_prediction_research_paper.pdf` - Reference research paper.
- `healthcare-dataset-stroke-data.csv` - Stroke prediction dataset.
- `ML-Project.ipynb` - Earlier project implementation.
- `README.md` - Project overview and reproduction results.

## Future Work

- Publish or infer a tuned hyperparameter grid for a closer reproduction.
- Add precision-recall curves and threshold tuning.
- Compare alternative encodings and missing-value strategies.
- Evaluate balanced accuracy, cost-sensitive learning, and probability calibration.
- Use cross-validation on oversampling and preprocessing pipelines for further leakage checks.
