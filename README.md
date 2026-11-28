# Stroke Prediction - Machine Learning Project

This project applies a machine learning workflow to predict the likelihood of stroke using patient health and demographic data.

## Project Status

The initial implementation is complete.

### Work Completed

- Loaded the healthcare stroke dataset and inspected its structure.
- Removed the unique `id` column from the dataset.
- Identified missing values and class imbalance.
- Imputed missing `bmi` values using the mean.
- Applied one-hot encoding to categorical features.
- Split the data into training and testing sets.
- Addressed class imbalance with `RandomOverSampler`.
- Trained a logistic regression classifier.
- Evaluated the model using accuracy.
- Recorded an initial test accuracy of approximately **94.13%**.

## Dataset

The project uses `healthcare-dataset-stroke-data.csv`.

- Original dataset shape: **5110 rows and 12 columns**
- Dataset shape after removing `id`: **5110 rows and 11 columns**
- Target column: `stroke`
- Missing values: **201** missing values in `bmi`
- Stroke values:
  - `0` (no stroke): **4861**
  - `1` (stroke): **249**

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

## Current Workflow

The implementation in `ML-Project.ipynb` currently follows these steps:

1. Load the CSV file and remove the `id` column.
2. Separate features and the `stroke` target.
3. Inspect the dataset shape, data types, missing values, and target distribution.
4. Use `SimpleImputer` with the mean strategy for `bmi`.
5. Use `OneHotEncoder` for categorical features.
6. Split the data into 80% training and 20% testing data.
7. Apply `RandomOverSampler` with a sampling strategy of `0.5`.
8. Train a logistic regression model through an imbalanced-learn pipeline.
9. Generate predictions and calculate accuracy.

## Requirements

The notebook uses:

- Python
- pandas
- NumPy
- scikit-learn
- imbalanced-learn
- Jupyter Notebook

Install the dependencies with:

```bash
pip install pandas numpy scikit-learn imbalanced-learn jupyter
```

## Running the Project

1. Clone or download this repository.
2. Install the required Python packages.
3. Open `ML-Project.ipynb` in Jupyter Notebook or JupyterLab.
4. Run the notebook cells from top to bottom.

The notebook currently contains an absolute dataset path:

```python
path = "/home/saadm/University/6th Semester/ML-Sir Qaiser Habib/ML-Project"
```

Update this path if the repository is located in another directory.

## Files

- `ML-Project.ipynb` - Data loading, preprocessing, oversampling, model training, and evaluation.
- `healthcare-dataset-stroke-data.csv` - Healthcare stroke dataset.
- `README.md` - Project overview and current progress.

## Next Steps

- Replace the hard-coded dataset path with a relative path.
- Add additional preprocessing for numerical features.
- Compare logistic regression with other classifiers.
- Add precision, recall, F1-score, and confusion matrix evaluation.
- Perform cross-validation and hyperparameter tuning.
- Investigate misleading high accuracy caused by class imbalance.
