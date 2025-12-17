import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from preprocess import preprocess  # your preprocessing function

# --------------------------
# Step 1: Load dataset
# --------------------------
data_path = 'data/intents.csv'
df = pd.read_csv(data_path)

# --------------------------
# Step 2: Preprocess queries
# --------------------------
def preprocess_queries(queries):
    """
    Preprocess each query using your preprocessing pipeline,
    then join tokens back into a string for vectorization.
    """
    return [' '.join(preprocess(text)) for text in queries]

df['processed_query'] = preprocess_queries(df['query'])

X = df['processed_query']  # Features
y = df['intent']           # Labels

# --------------------------
# Step 3: Vectorize text
# --------------------------
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# --------------------------
# Step 4: Train classifier with OneVsRest
# --------------------------
# Explicit multi_class support via attribute for older sklearn versions
base_clf = LogisticRegression(
    solver='liblinear',  # works in old and new scikit-learn
    max_iter=500
)
# Some older sklearn builds lack the multi_class init arg; set attribute manually
if not hasattr(base_clf, "multi_class"):
    base_clf.multi_class = "ovr"

clf = OneVsRestClassifier(base_clf)
clf.fit(X_vec, y)

# --------------------------
# Step 5: Save model & vectorizer
# --------------------------
with open('model/intent_model.pkl', 'wb') as f:
    pickle.dump(clf, f)

with open('model/vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("Training complete. Model and vectorizer saved.")
