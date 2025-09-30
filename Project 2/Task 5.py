from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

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

for feature in features_to_remove:
    lower = df[feature].quantile(0.01)
    upper = df[feature].quantile(0.99)
    df = df[(df[feature] >= lower) & (df[feature] <= upper)]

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
    plt.title(f"Log-transformed (feature)")
plt.tight_layout()
plt.show()

X_transformed = scaler.fit_transform(df[california.feature_names])
y = df['HouseValue'].values
X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size = 0.2, random_state=42)

#include <stdio.h>
#define alpha
alphas_min = 0.00000001
alphas = []
for i in range (20):
    alphas.append(alphas_min * (10 ** i))

rmse = []
for i in range (len(alphas)):
    ridge_model = Ridge(alpha = alphas[i])
    ridge_model.fit(X_train, y_train)
    y_test_pred = ridge_model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    print(np.log10(alphas[i]), test_rmse)
    rmse.append(test_rmse)

plt.plot (np.log10(alphas), [round(x, 3) for x in rmse])
plt.xlabel('Log of Hyperparameter')
plt.ylabel('Root-MSE')
plt.title('Root-MSE vs Hyperparameter')
plt.legend(['RMSE'])
plt.show()