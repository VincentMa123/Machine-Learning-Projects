# Neural Networks Exercise: Human Activity Recognition

## Overview
Train neural networks to predict human activities using the **UCI Human Activity Recognition (HAR) Dataset** with accelerometer and gyroscope data from smartphones.

## Tasks

### Task 1: Sklearn MLP vs Random Forest
- Use `sklearn.neural_network.MLPClassifier` and `sklearn.ensemble.RandomForestClassifier`
- Compare prediction accuracy - which performs better?

### Task 2: Custom Neural Network
- Build your own neural network (PyTorch/Keras)
- Document architecture and number of trainable parameters
- Plot training/validation loss vs epochs
- Use early stopping to prevent overfitting
- Compare with Task 1 results

### Task 3: Model Comparison
- Compare predictions from Task 1 and Task 2
- Analyze accuracy, confusion matrices, and failure cases

## Setup
```bash
pip install numpy pandas scikit-learn matplotlib seaborn torch tensorflow
```

Download UCI HAR Dataset from [UCI repository](https://archive.ics.uci.edu/ml/datasets/Human+Activity+Recognition+Using+Smartphones)
