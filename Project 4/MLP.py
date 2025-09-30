import random
from deap import base, creator, tools, algorithms
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
# Load data
X_train = np.loadtxt(r"UCI HAR Dataset\train\X_train.txt").astype(float)
Y_train = np.loadtxt(r"UCI HAR Dataset\train\Y_train.txt").astype(float)
X_test = np.loadtxt(r"UCI HAR Dataset\test\X_test.txt").astype(float)
Y_test = np.loadtxt(r"UCI HAR Dataset\test\Y_test.txt").astype(float)

with open(r"UCI HAR Dataset\features.txt") as file:
    features = [line.strip().split()[1] for line in file.readlines()]
print(f"Number of features: {len(features)}")

# Outlier removal using Isolation Forest
iso = IsolationForest(contamination=0.01, random_state=42)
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

# Define Genetic Algorithm setup
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_layers", random.randint, 1, 5)  # Number of layers
toolbox.register("attr_neurons", random.randint, 50, 200)  # Neurons per layer
toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_layers, toolbox.attr_neurons), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# evaluation function based on accuracy
def evaluate(individual):
    # Convert to integers and clamp to valid ranges
    num_layers = max(1, min(5, int(round(individual[0]))))
    neurons_per_layer = max(50, min(200, int(round(individual[1]))))

    mlp = MLPClassifier(hidden_layer_sizes=(neurons_per_layer,) * num_layers,
                        max_iter=1000, activation="relu", random_state=42)

    # Train/test split (80% training, 20% validation)
    X_train_split, X_validation_split, Y_train_split, Y_validation_split = train_test_split(
        X_train, Y_train, test_size=0.2, random_state=42
    )

    # Train the model
    mlp.fit(X_train_split, Y_train_split)

    # Predict and calculate accuracy
    y_pred = mlp.predict(X_validation_split)
    return accuracy_score(Y_validation_split, y_pred),

# Register genetic algorithm operations
toolbox.register("mate", tools.cxTwoPoint)  # Two-point crossover
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)  # Mutation
toolbox.register("select", tools.selTournament, tournsize=3)  # Tournament selection
toolbox.register("evaluate", evaluate)

# Create population
population = toolbox.population(n=10)

# Run the genetic algorithm
algorithms.eaSimple(population, toolbox, cxpb=0.7, mutpb=0.2, ngen=10, verbose=True)

# Get the best individual
best_individual = tools.selBest(population, 1)[0]
print("Best architecture:", best_individual)

n_layers = int(round(best_individual[0]))
n_neurons = int(round(best_individual[1]))
hidden = (n_neurons,) * n_layers


# Build a small pipeline so scaling + MLP happen together
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('mlp', MLPClassifier(
        hidden_layer_sizes=hidden,
        activation='relu',
        solver='adam',
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=20,
        max_iter=200,
        random_state=42
    ))
])


param_grid = {
    'mlp__alpha': [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
}

# 5-fold CV
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1,
    verbose=2
)

# Run the search
grid.fit(X_train, Y_train)

print("Best alpha:", grid.best_params_['mlp__alpha'])
print("Best CV accuracy:", grid.best_score_)

# Evaluate on test set
best_model = grid.best_estimator_

#Number of epochs
n_epochs = best_model.named_steps['mlp'].n_iter_
print("Number of epochs run:", n_epochs)

test_acc = best_model.score(X_test, Y_test)
print("Test accuracy with best alpha:", test_acc)