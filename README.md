# Digit Recognizer with Classical ML

A Kaggle notebook that classifies handwritten digits (0 to 9) from the [Digit Recognizer](https://www.kaggle.com/c/digit-recognizer) competition data. It uses classical machine learning models, not neural networks. Five tuned models are compared with cross-validation, then four of them are combined in a stacking ensemble.

## How it works

1. Load the 42,000 labelled training images and scale the pixels to the 0-1 range.
2. Drop pixels that never change. This cuts the features from 784 to 708.
3. Read the best hyperparameters for each model from `results_df.csv`, a file saved from an earlier tuning stage.
4. Check the top five models with stratified 5-fold cross-validation.
5. Train a stacking classifier on the full training set. The base models are RBF SVM, LightGBM, XGBoost and Random Forest, with logistic regression as the final model.
6. Save the model with `joblib` and write a Kaggle submission file.

## Results

Mean scores on the held-out folds of 5-fold cross-validation, from the saved notebook output:

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| RBF SVM | 0.9823 | 0.9822 |
| LightGBM | 0.9793 | 0.9792 |
| XGBoost | 0.9758 | 0.9757 |
| CatBoost | 0.9664 | 0.9662 |
| Random Forest | 0.9606 | 0.9604 |

The models were tuned in an earlier stage that is not shown, possibly on the same data, so these scores may be slightly optimistic.

The notebook does not record a score for the stacking ensemble, so there is no evidence here that it beats the SVM alone.

## Tech used

Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, CatBoost, joblib

## Run it

The notebook was run on Kaggle with a Tesla P100 GPU and reads from Kaggle paths.

1. Import `digit-recognizer.ipynb` into Kaggle and turn on a GPU.
2. Add the Digit Recognizer competition data.
3. Provide `results_df.csv` at `/kaggle/input/results-file/results_df.csv`. It needs a `Model` column and a `Best Params` column that holds each model's parameters as a Python dict string, with the best models first.
4. Run the cells from top to bottom. Training the stack is slow: fitting the SVM folds alone took about 53 minutes in the saved run.

To run it elsewhere, change the `/kaggle/input/...` paths and the GPU settings of the models.

## Known limitations

- `results_df.csv` is not in this repo, so the notebook does not run as it is.
- The code of the tuning stage is not included either. Optuna is installed and imported, but not used in this notebook.
- The trained model and the submission file are not in the repo.
