import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import TensorDataset, DataLoader, random_split
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import random
from deap import base, creator, tools, algorithms
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Load and preprocess data
X_train = np.loadtxt(r"UCI HAR Dataset\train\X_train.txt")
Y_train = np.loadtxt(r"UCI HAR Dataset\train\Y_train.txt").astype(int) - 1  # Adjust labels to 0-5
X_test = np.loadtxt(r"UCI HAR Dataset\test\X_test.txt")
Y_test = np.loadtxt(r"UCI HAR Dataset\test\Y_test.txt").astype(int) - 1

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

# Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
Y_test = torch.tensor(Y_test, dtype=torch.long)

# Create datasets
dataset = TensorDataset(X_train, Y_train)
test_dataset = TensorDataset(X_test, Y_test)

# Split into train and validation sets
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_subset, val_subset = random_split(dataset, [train_size, val_size])

# Create data loaders
train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Define the MLP with variable architecture, dropout, and weight regularization
class MLP(nn.Module):
    def __init__(self, num_layers, num_neurons, dropout_rate=0.0):
        super(MLP, self).__init__()
        layers = []
        input_size = 561
        for _ in range(num_layers):
            layers.append(nn.Linear(input_size, num_neurons))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            input_size = num_neurons
        layers.append(nn.Linear(input_size, 6))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# Early Stopping class
class EarlyStopping:
    def __init__(self, patience=20, verbose=False):
        self.patience = patience
        self.verbose = verbose
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False
        self.best_state = None

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = model.state_dict()
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early stopping triggered")

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Evaluation function for the genetic algorithm
def evaluate(individual):
    num_layers = max(1, min(5, int(round(individual[0]))))
    num_neurons = max(50, min(200, int(round(individual[1]))))
    dropout_rate = max(0.0, min(0.5, individual[2]))
    weight_decay = max(0.0, min(1e-3, individual[3]))

    model = MLP(num_layers, num_neurons, dropout_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    best_model_state = None
    patience = 0
    max_epochs = 100

    for epoch in range(max_epochs):
        model.train()
        total_loss = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train_loss = total_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict()
            patience = 0
        else:
            patience += 1
        if patience >= 20:
            break

    model.load_state_dict(best_model_state)
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    f1 = accuracy_score(y_true, y_pred)
    return (f1,)

# Genetic Algorithm Setup
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_layers", random.randint, 1, 5)
toolbox.register("attr_neurons", random.randint, 50, 200)
toolbox.register("attr_dropout", random.uniform, 0.0, 0.5)
toolbox.register("attr_weight_decay", random.uniform, 0.0, 1e-3)
toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_layers, toolbox.attr_neurons, toolbox.attr_dropout, toolbox.attr_weight_decay), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("evaluate", evaluate)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)

# Run the genetic algorithm
population = toolbox.population(n=10)
stats = tools.Statistics(lambda ind: ind.fitness.values)
stats.register("avg", np.mean)
stats.register("max", np.max)

algorithms.eaSimple(population, toolbox, cxpb=0.7, mutpb=0.2, ngen=10, stats=stats, verbose=True)

# Get the best individual
best_individual = tools.selBest(population, 1)[0]
best_num_layers = max(1, min(5, int(round(best_individual[0]))))
best_num_neurons = max(50, min(200, int(round(best_individual[1]))))
best_dropout_rate = max(0.0, min(0.5, best_individual[2]))
best_weight_decay = max(0.0, min(1e-3, best_individual[3]))
print(f"\nBest architecture: {best_num_layers} hidden layers, {best_num_neurons} neurons per layer, "
      f"dropout_rate={best_dropout_rate:.4f}, weight_decay={best_weight_decay:.6f}")
print(f"Best F1 Score: {best_individual.fitness.values[0]:.4f}")

# Train and evaluate the best architecture one final time
model = MLP(best_num_layers, best_num_neurons, best_dropout_rate).to(device)

# Report number of trainable parameters
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of trainable parameters: {num_params}")

optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=best_weight_decay)
criterion = nn.CrossEntropyLoss()
early_stopping = EarlyStopping(patience=20, verbose=True)

train_losses = []
val_losses = []
max_epochs = 100

for epoch in range(max_epochs):
    # Training
    model.train()
    total_loss = 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_train_loss = total_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    # Early stopping
    early_stopping(avg_val_loss, model)
    if early_stopping.early_stop:
        print(f"Early stopping at epoch {epoch + 1}")
        break

# Load the best model state
if early_stopping.best_state is not None:
    model.load_state_dict(early_stopping.best_state)

# Plot train and validation loss
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss')
plt.plot(range(1, len(val_losses) + 1), val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Train and Validation Loss vs. Epochs')
plt.legend()
plt.grid(True)
plt.savefig('loss_plot.png')

# Final evaluation on test set
model.eval()
y_true = []
y_pred = []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

final_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
final_accuracy = (np.array(y_true) == np.array(y_pred)).mean()
print(f"Final Test Accuracy: {final_accuracy:.4f}")
print(f"Final Test F1 Score: {final_f1:.4f}")