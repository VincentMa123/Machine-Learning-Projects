import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer, WordNetLemmatizer
import re

# 1. Load data
data_train = fetch_20newsgroups(subset='train')
data_test = fetch_20newsgroups(subset='test')
X_train, y_train = data_train.data, data_train.target
X_test, y_test = data_test.data, data_test.target

# 2. Build custom tokenizer without spell correction
WORD_RE = re.compile(r"[A-Za-z]+")
stemmer = PorterStemmer()
lemmatize = WordNetLemmatizer()
stemmed_stops = {stemmer.stem(w) for w in ENGLISH_STOP_WORDS}

def custom_tokenizer(doc):
    doc = doc.lower()
    raw_tokens = WORD_RE.findall(doc)
    out = []
    for t in raw_tokens:
        lemma = lemmatize.lemmatize(t)  # Directly lemmatize the token
        stem = stemmer.stem(lemma)
        if stem not in stemmed_stops:
            out.append(stem)
    return out

# 3. Build the pipeline
pipe_ngram = Pipeline([
    ('tfidf', TfidfVectorizer(
        tokenizer=custom_tokenizer,
        lowercase=False,  # Already lowercased in tokenizer
        max_features=10000,
        token_pattern=None
    )),
    ('rf', RandomForestClassifier(
        n_estimators=1000,
        max_features='log2',
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    ))
])

# 4. Define hyperparameter grid
param_grid = {
    'tfidf__ngram_range': [(1,1), (1,2), (1,3), (1,4)],
    'rf__max_depth': [None, 10, 20, 30, 40],
}

# 5. Grid search with cross-validation
gs_ngram = GridSearchCV(
    pipe_ngram,
    param_grid,
    cv=3,
    n_jobs=-1,
    verbose=2
)
gs_ngram.fit(X_train, y_train)

# 6. Evaluate the best model
best_ngram = gs_ngram.best_estimator_
y_pred_ngram = best_ngram.predict(X_test)
acc_ngram = accuracy_score(y_test, y_pred_ngram)

print(f"Best n-gram: {gs_ngram.best_params_['tfidf__ngram_range']}")
print(f"Best max_depth: {gs_ngram.best_params_['rf__max_depth']}")
print(f"Accuracy: {acc_ngram:.4f}\n")
print(classification_report(
    y_test, y_pred_ngram,
    target_names=data_test.target_names,
    zero_division=0
))