# California Housing Linear Regression

In this exercise, you will train and evaluate linear regression models with Ridge and Lasso regularization to predict the median home value for Californian houses using scikit-learn’s California Housing dataset.

## Tasks

1. **Ordinary Least Squares (OLS) Regression**

   - Train a linear regression model **without** regularization using a classical statistics library (e.g., `statsmodels`).
   - Do **not** perform a train–test split for this task.
   - Report and discuss the regression coefficients. Do you observe any surprising or noteworthy values?

2. **Ridge Regression & Model Evaluation**

   - Split the dataset into training (80%) and testing (20%) subsets.
   - Train a Ridge regression model using 5-fold cross-validation on the training set to select the best regularization parameter (alpha).
   - Evaluate the final model on the held-out test set using appropriate metrics (e.g., MSE, R²).
   - Discuss how well the model predicts median house value and put your results into perspective.

3. **Feature Importance**

   - From the best Ridge model, identify the most important feature (highest absolute coefficient).
   - Explain why this feature might have the strongest relationship with median house value.

4. **Lasso Regression Comparison**

   - Repeat Task 2 using Lasso regularization instead of Ridge.
   - Compare Ridge vs. Lasso performance on the test set and discuss which model works better and why.

5. **Regularization Path**

   - Without cross-validation, fix a grid of regularization strengths (alpha values) on a logarithmic scale.
   - For each alpha, train a Ridge or Lasso model and record an out-of-sample performance metric on the test set.
   - Plot the regularization path: alpha on the x-axis (log scale) and your chosen performance metric on the y-axis.

## Data Source

- **Dataset:** California Housing dataset from scikit-learn

## Getting Started

1. **Install Dependencies**

   ```bash
   pip install scikit-learn pandas statsmodels matplotlib
   ```

2. **Load the Data**

   ```python
   from sklearn.datasets import fetch_california_housing
   import pandas as pd

   data = fetch_california_housing(as_frame=True)
   df = pd.concat([data.data, data.target.rename('MedHouseVal')], axis=1)
   ```

## References

- [Scikit-learn California Housing Dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)

---


