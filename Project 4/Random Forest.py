# Import necessary libraries
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import numpy as np
from sklearn.model_selection import GridSearchCV

# Load the data
X_train = np.loadtxt(r"UCI HAR Dataset\train\X_train.txt")
Y_train = np.loadtxt(r"UCI HAR Dataset\train\Y_train.txt")
X_test = np.loadtxt(r"UCI HAR Dataset\test\X_test.txt")
Y_test = np.loadtxt(r"UCI HAR Dataset\test\Y_test.txt")

# Load feature names
with open(r"UCI HAR Dataset\features.txt") as file:
    features = [line.strip().split()[1] for line in file.readlines()]
print(len(features))

# Outlier removal using Isolation Forest
iso = IsolationForest(contamination=0.005, random_state=42)
iso.fit(X_train)
inliers = iso.predict(X_train) == 1


X_train = X_train[inliers]
Y_train = Y_train[inliers]

print(f"Number of outliers removed: {np.sum(~inliers)}")
print(f"Training samples after outlier removal: {X_train.shape[0]}")


# Standardize the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


param_grid = {
    'n_estimators': [1000],
    'max_depth': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'min_samples_split': [2],
    'min_samples_leaf': [2],
    'bootstrap': [True]
}


rf = RandomForestClassifier(random_state = 42)

grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)

grid_search.fit(X_train, Y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Accuracy:", grid_search.best_score_)

best_rf = grid_search.best_estimator_

# Fit the best model to the training data
best_rf.fit(X_train, Y_train)

y_pred = best_rf.predict(X_test)

# Evaluate the model using Accuracy and classification report
print("Classification report:", classification_report(Y_test, y_pred, target_names=data_train.target_names, zero_division=1))
print("Accuracy :", accuracy_score(Y_test, y_pred))