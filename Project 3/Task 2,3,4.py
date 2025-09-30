import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression

# Load data
train_data = pd.read_csv('train.csv')
y = train_data['Survived']

# Process Data
scaler = StandardScaler()
train_data['Sex'] = train_data['Sex'].map({'male': 0, 'female': 1})
train_data['Age'].fillna(train_data['Age'].median(), inplace=True)
train_data = pd.get_dummies(train_data, columns=['Embarked'], drop_first=True)

# Select features
features = ['Pclass', 'Sex', 'Fare', 'SibSp', 'Parch', 'Age']
features_log = ['Pclass', 'Fare', 'SibSp', 'Parch', 'Age']
features_remove = ['SibSp', 'Parch']
X = train_data[features]
df = X.copy()

plt.figure(figsize=(12, 8))
for i, feature in enumerate(features):
    plt.subplot(2, 3, i + 1)
    sns.boxplot(x=df[feature])
    plt.title(f"Before Outlier Handling: {feature}")
plt.tight_layout()
plt.show()

# Outlier removal
for feature in features_remove:
    lower = df[feature].quantile(0.01)
    upper = df[feature].quantile(0.81)
    df = df[(df[feature] >= lower) & (df[feature] <= upper)]

# Log transformation
for feature in features_log:
    df[feature] = np.log1p(df[feature])

# Plot after outlier handling
plt.figure(figsize=(12, 8))
for i, feature in enumerate(features):
    plt.subplot(2, 3, i + 1)
    sns.boxplot(x=df[feature])
    plt.title(f"After Outlier Handling: {feature}")
plt.tight_layout()
plt.show()

# Update target variable after filtering
y = train_data.loc[df.index, 'Survived'].values

# Standardize data
X_transformed = scaler.fit_transform(df)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=42)

# Cross-Validation for Hyperparameter
log_reg = LogisticRegression(solver='liblinear', penalty='l2')
param_grid = {'C': np.logspace(-4, 4, 10)}
grid_search = GridSearchCV(estimator=log_reg, param_grid=param_grid, cv=5)
grid_search.fit(X_train, y_train)
best_C = grid_search.best_params_['C']

print(f"Best hyperparameter C: {best_C}")

# Train Logistic Regression
best_C = grid_search.best_params_['C']
log_reg_best = LogisticRegression(solver='liblinear', penalty='l2', C=best_C)
log_reg_best.fit(X_train, y_train)

# Predict on test set
y_pred_prob = log_reg_best.predict_proba(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

# Get Regression Coefficients
feature_names = df.columns
coefficients = log_reg_best.coef_[0]
coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
coef_df = coef_df.sort_values(by='Coefficient', ascending=False)
print(coef_df)

# Model Evaluation
print("Validation Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Create subplots for logistic regression curves
fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(15, 10))
axes = axes.flatten()

# Fit logistic regression for each feature
for i, feature in enumerate(features):
    X_feature = df[[feature]]
    X_feature_sm = sm.add_constant(X_feature)

    # Fit logistic regression model for the feature
    logit_model_feature = sm.Logit(y, X_feature_sm).fit(disp=0)

    # Create range for plotting
    X_range = np.linspace(X_feature[feature].min(), X_feature[feature].max(), 100)
    X_range_sm = sm.add_constant(X_range)

    # Predict probabilities
    y_prob = logit_model_feature.predict(X_range_sm)

    # Plot
    sns.scatterplot(x=df[feature], y=y, alpha=0.5, ax=axes[i], label="Actual Data")
    axes[i].plot(X_range, y_prob, color="red", label="Logistic Curve")
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel("Survival Probability")
    axes[i].set_title(f"Logistic Regression Curve for {feature}")
    axes[i].legend()

plt.tight_layout()
plt.show()