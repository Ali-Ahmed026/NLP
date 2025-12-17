import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from preprocess import preprocess

# Step 1: Load intents data
data_path = 'data/intents.csv'
df = pd.read_csv(data_path)

# Step 2: Preprocess queries (same as during training)
def preprocess_queries(queries):
    """
    Preprocess each query using the pipeline and join tokens for vectorization.
    """
    return [' '.join(preprocess(text)) for text in queries]

df['processed_query'] = preprocess_queries(df['query'])
X = df['processed_query']
y = df['intent']

# Step 3: Load vectorizer and model
with open('model/vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('model/intent_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Step 4: Vectorize data
X_vec = vectorizer.transform(X)

# Step 5: Split for evaluation (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42, stratify=y)

# Step 6: Predict and evaluate
# If the model was trained on all data, this will still work for overall metrics
y_pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print(f'Accuracy: {acc:.4f}')

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))
print('\nConfusion Matrix:')
print(pd.DataFrame(cm, index=sorted(y.unique()), columns=sorted(y.unique())))

# Classification Report (precision, recall, F1 by intent)
print('\nClassification Report:')
print(classification_report(y_test, y_pred, target_names=sorted(y.unique())))

