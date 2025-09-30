import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import fetch_20newsgroups
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
import gensim.downloader as api
import warnings

# Load data
data_train = fetch_20newsgroups(subset='train')
data_test  = fetch_20newsgroups(subset='test')
X_train, y_train = data_train.data, data_train.target
X_test,  y_test  = data_test.data,  data_test.target

# Load Word2Vec
word2vec = api.load("word2vec-google-news-300")

# Preprocessing
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
tokenizer = RegexpTokenizer(r"[A-Za-z]+")

# Optional filtering
word_counts = {}
for doc in X_train:
    toks = {t.lower() for t in tokenizer.tokenize(doc)}
    for t in toks:
        word_counts[t] = word_counts.get(t, 0) + 1

# Embedding function
def doc_embedding_mean(doc):
    tokens = [
        lemmatizer.lemmatize(t.lower())
        for t in tokenizer.tokenize(doc)
        if t.lower() not in stop_words and len(t) > 2 and word_counts.get(t.lower(), 0) >= 5
    ]
    vecs = [word2vec[t] for t in tokens if t in word2vec]
    return np.mean(vecs, axis=0) if vecs else np.zeros(word2vec.vector_size)

# Generate full embeddings
X_train_full = np.vstack([doc_embedding_mean(d) for d in X_train])
X_test_full  = np.vstack([doc_embedding_mean(d) for d in X_test])

# Dimensionalities to test
dims = [50, 100, 150, 200, 250, 300]
accuracies = []

for dim in dims:
    # Reduce dimensionality using PCA
    pca = PCA(n_components=dim, random_state=42)
    X_train_reduced = pca.fit_transform(X_train_full)
    X_test_reduced  = pca.transform(X_test_full)

    # Train classifier
    clf = RandomForestClassifier(
        n_estimators=1000,
        max_features='log2',
        max_depth=None,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    clf.fit(X_train_reduced, y_train)
    y_pred = clf.predict(X_test_reduced)

    # Record accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy with {dim} dims: {acc:.4f}")
    accuracies.append(acc)

# Plot results
plt.figure(figsize=(8, 5))
plt.plot(dims, accuracies, marker='o', linestyle='-', color='b')
plt.title("Task 3: Accuracy vs. Embedding Dimensionality")
plt.xlabel("Embedding Dimensionality")
plt.ylabel("Accuracy")
plt.grid(True)
plt.xticks(dims)
plt.ylim(0.5, 0.85)
plt.show()
