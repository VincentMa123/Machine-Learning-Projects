import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

# Load dataset and prepare DataFrame
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['HouseValue'] = california.target

# Plot initial distributions
plt.figure(figsize=(12, 8))
for i, feature in enumerate(california.feature_names):
    plt.subplot(3, 3, i+1)
    sns.boxplot(x=df[feature])
    plt.title(f"Boxplot of {feature}")
plt.tight_layout()
plt.show()

# Outlier handling and transformation
features_to_log = ['MedInc', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']
features_to_clip = ['AveOccup', 'AveRooms', 'AveBedrms']

for feature in features_to_clip:
    lower = df[feature].quantile(0.01)
    upper = df[feature].quantile(0.99)
    df = df[(df[feature] >= lower) & (df[feature] <= upper)]

for feature in features_to_log:
    min_val = df[feature].min()
    df[feature] = np.log(df[feature] - min_val + 1)  # Corrected log transform

# Plot transformed distributions
plt.figure(figsize=(12, 8))
for i, feature in enumerate(features_to_log):
    plt.subplot(2, 3, i+1)
    sns.boxplot(x=df[feature])
    plt.title(f"Log-transformed {feature}")
plt.tight_layout()
plt.show()

# Prepare data for modeling
scaler = StandardScaler()
X = df[california.feature_names]
y = df['HouseValue'].values
X_transformed = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_transformed, y, test_size=0.2, random_state=42
)

# LassoCV with cross-validation
alphas = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]  # Added intermediate values
kf = KFold(n_splits=5, shuffle=True, random_state=42)
lasso_cv = LassoCV(alphas=alphas, cv=kf, random_state=42)
lasso_cv.fit(X_train, y_train)

best_alpha = lasso_cv.alpha_
print(f"Best alpha: {best_alpha}")

# Feature importance
coeff_df = pd.DataFrame({
    'Feature': california.feature_names,
    'Coefficient': lasso_cv.coef_
}).sort_values('Coefficient', ascending=False)

print("\nFeature Coefficients:")
print(coeff_df)

# Bootstrapping for RMSE estimation
rmse_vals = []
for _ in range(1000):
    X_bs, y_bs = resample(X_test, y_test, replace=True)
    y_bs_pred = lasso_cv.predict(X_bs)
    rmse_vals.append(np.sqrt(mean_squared_error(y_bs, y_bs_pred)))

rmse_vals = np.array(rmse_vals)
print(f"\nBootstrap Mean RMSE: {rmse_vals.mean():.4f}")
print(f"Bootstrap STD RMSE: {rmse_vals.std():.4f}")

# Naive benchmark (mean predictor)
naive_pred = np.full(y_test.shape, y_train.mean())
naive_rmse = np.sqrt(mean_squared_error(y_test, naive_pred))
print(f"Naive Benchmark RMSE: {naive_rmse:.4f}")

# Actual vs Predicted plot
y_test_pred = lasso_cv.predict(X_test)

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'k--', lw=2)  # Diagonal line
plt.xlabel('Actual House Value')
plt.ylabel('Predicted House Value')
plt.title('Actual vs Predicted House Values (Training Set)')
plt.grid(True)
plt.show()