from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.utils import resample
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import seaborn as sns

# Load the California housing dataset
california = fetch_california_housing()
scaler = StandardScaler()

X = california.data
y = california.target

# Handle outliers
df = pd.DataFrame(X, columns=california.feature_names)
df['HouseValue'] = y

# Plot the distribution of each feature
plt.figure(figsize=(12, 8))
for i, feature in enumerate(california.feature_names):
    plt.subplot(3, 3, i + 1)
    sns.boxplot(x=df[feature])
    plt.title(f"Boxplot of {feature}")
plt.tight_layout()
plt.show()

features_to_log = ['MedInc', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']
features_to_remove = ['AveOccup', 'AveRooms', 'AveBedrms']

# Remove outliers
for feature in features_to_remove:
    lower = df[feature].quantile(0.01)
    upper = df[feature].quantile(0.99)
    df = df[(df[feature] >= lower) & (df[feature] <= upper)]

# Log transformation
for feature in features_to_log:
    min_val = df[feature].min()
    df[feature] = df[feature] - min_val + 1

for feature in features_to_log:
    df[feature] = np.log(df[feature])

# Check distributions after transformation
plt.figure(figsize=(12, 8))
for i, feature in enumerate(features_to_log):
    plt.subplot(2, 3, i + 1)
    sns.boxplot(x=df[feature])
    plt.title(f"Log-transformed {feature}")
plt.tight_layout()
plt.show()

# Prepare data for modeling
X_transformed = scaler.fit_transform(df[california.feature_names])
y = df['HouseValue'].values

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=42)

# Ridge regression with cross-validation
alphas = [0.0001, 0.001, 0.01, 0.1, 10, 100]
kf = KFold(n_splits=5, shuffle=True, random_state=42)
ridge_cv = RidgeCV(alphas=alphas, cv=kf, scoring='neg_mean_squared_error')
ridge_cv.fit(X_train, y_train)
print(ridge_cv.alpha_)

# Create coefficient dataframe
coeff_df = pd.DataFrame({'Feature': california.feature_names, 'Coefficient': ridge_cv.coef_})
coeff_df = coeff_df.sort_values(by='Coefficient', ascending=False)
print(coeff_df)

# Bootstrap
accuracy = []
for i in range(1000):
    X_bs, y_bs = resample(X_test, y_test, replace=True)
    y_bs_pred = ridge_cv.predict(X_bs)
    accuracy.append(np.sqrt(mean_squared_error(y_bs, y_bs_pred)))

accuracy = np.array(accuracy)
print(f"Bootstrap Mean RMSE: {np.mean(accuracy):.4f}")
print(f"Bootstrap STD RMSE: {np.std(accuracy):.4f}")

# Naive Benchmark
model_naive = np.mean(y_train)
naive_mse = np.sqrt(mean_squared_error(y_test, [model_naive] * len(y_test)))
print(f"Naive Benchmark RMSE: {naive_mse:.4f}")

# Plot actual vs. predicted values for the training set
plt.figure(figsize=(10, 6))
y_test_pred = ridge_cv.predict(X_test)
plt.scatter(y_test, y_test_pred, alpha=0.5)
plt.xlabel('Actual House Prices (Training Data)')
plt.ylabel('Predicted House Prices')
plt.title('Actual vs. Predicted Prices (Training Set)')
plt.legend(['Predicted Value'])
plt.show()