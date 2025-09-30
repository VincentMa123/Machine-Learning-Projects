# Exercise: Text Embeddings

## Tasks

### Task 1: Random Forest with N-grams
Train a random forest classifier with n-grams (hyperp   arameter) to classify news articles. How good are you at predicting news type? Which type of news is particularly hard to classify?

### Task 2: Word2Vec Embeddings
Use a pre-trained word2vec algorithm (or similar) to embed the text from the 20 newsgroup dataset. Replace the previous n-gram text representation by (some pre-trained) embeddings. Does your prediction accuracy improve significantly?

### Task 3: Embedding Dimensionality Analysis
For Task 2, can you notice a strong performance dependency on the embedding dimensionality?

## Setup
```bash
pip install numpy pandas scikit-learn matplotlib gensim nltk
```

Load the 20 Newsgroups dataset using sklearn:
```python
from sklearn.datasets import fetch_20newsgroups
```
