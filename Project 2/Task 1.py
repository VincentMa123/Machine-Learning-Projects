from sklearn.datasets import fetch_california_housing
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
y = df['HouseValue'].values
X_transformed = scaler.fit_transform(df[california.feature_names])

X_transformed = sm.add_constant(X_transformed)

# Fit OLS model
model = sm.OLS(y, X_transformed).fit()
print(model.summary())

# Make predictions
y_pred = model.predict(X_transformed)

# Plot actual vs predicted values
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y, y=y_pred, alpha=0.5)
plt.xlabel('Actual House Prices')
plt.ylabel('Predicted House Prices')
plt.title('Actual vs. Predicted House Price')
plt.legend(['Predicted Value'])
plt.show()