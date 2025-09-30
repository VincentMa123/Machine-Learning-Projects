# Titanic Survivor Prediction: Logistic Regression
## Prerequisites

- Python 3.8 or higher
- Jupyter Notebook or JupyterLab
- Packages listed in `requirements.txt`:
  ```bash
  pip install -r requirements.txt
  ```
  Key libraries include:
  - `pandas`, `numpy` for data handling
  - `scikit-learn` for machine learning workflows
  - `statsmodels` for classical logistic regression
  - `matplotlib`, `seaborn` for visualization

## Data

Download the Titanic dataset from Kaggle:

- [train.csv](https://www.kaggle.com/competitions/titanic/data)
- [test.csv](https://www.kaggle.com/competitions/titanic/data)

Place both CSV files into the `data/` directory.

## Tasks

1. **Task 1**: Train a logistic regression *without* regularization using StatsModels. Observe and discuss any noteworthy behavior (e.g., coefficient estimates, convergence).
2. **Task 2**: Reserve 20% of the data as a test set. Use 5-fold cross-validation (e.g., via scikit-learn) to choose hyperparameters (if applicable). Evaluate how well the model predicts survival and contextualize your results.
3. **Task 3**: Determine which feature is most important to your logistic regression model and provide a rationale (e.g., by inspecting coefficients or feature importance scores).
4. **Task 4**: Perform sequential feature elimination: sort features by importance, remove the least important one at each step, retrain, and document predictive performance as a function of remaining features.
5. **Task 5**: Repeat the cross‑validated fit from Task 2, but optimize the **mean‑squared error** rather than cross‑entropy. Compare and contrast these results with Task 2 outcomes.

## Usage

1. Activate your Python environment:
   ```bash
   python -m venv venv && source venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter lab
   ```
4. Open and run the notebooks in the `notebooks/` folder in sequential order.
5. Review outputs in `results/` and customize scripts in `src/` as needed.



