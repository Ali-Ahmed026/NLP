import pickle
import pandas as pd
from preprocess import preprocess
# Defensive imports for model repair on older pickles
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

# Step 1: Load saved vectorizer and model
with open('model/vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('model/intent_model.pkl', 'rb') as f:
    model = pickle.load(f)


def _ensure_multiclass(estimator):
    """
    Older pickled LogisticRegression models (or those trained in older
    scikit-learn versions) may miss the `multi_class` attribute, causing
    AttributeError inside predict_proba. Patch it defensively.
    """
    if isinstance(estimator, LogisticRegression) and not hasattr(estimator, "multi_class"):
        estimator.multi_class = "ovr"


# Patch loaded model (supports both plain LogisticRegression and OneVsRest)
if isinstance(model, OneVsRestClassifier):
    for est in getattr(model, "estimators_", []):
        _ensure_multiclass(est)
else:
    _ensure_multiclass(model)

# Step 2: Load intent-response mapping from CSV (not for training, just for response lookup)
data = pd.read_csv('data/intents.csv')
# Create a dictionary: intent -> list of (query, response) pairs
dict_intent_responses = data.groupby('intent')['response'].apply(list).to_dict()

# Optional: Default fallback response
FALLBACK_RESPONSE = "Sorry, I didn't understand that. Can you please rephrase?"


def get_intent_and_confidence(user_input):
    """
    Preprocess user input, vectorize, and predict intent and confidence score.
    """
    clean = ' '.join(preprocess(user_input))
    vec = vectorizer.transform([clean])
    probs = model.predict_proba(vec)[0]
    best_idx = probs.argmax()
    best_intent = model.classes_[best_idx]
    confidence = probs[best_idx]
    return best_intent, confidence


def get_response(intent):
    """
    Select a random response from the available replies for the detected intent.
    """
    import random
    responses = dict_intent_responses.get(intent)
    if responses:
        return random.choice(responses)
    return FALLBACK_RESPONSE


def chatbot_reply(user_input, confidence_threshold=0.15, debug=False):
    """
    Complete chatbot interaction:
    - Predict intent and confidence
    - If above threshold, return a realistic response
    - Else, use fallback
    """
    intent, confidence = get_intent_and_confidence(user_input)
    if debug:
        print(f"[DEBUG] intent={intent} confidence={confidence:.3f}")
    if confidence >= confidence_threshold:
        return get_response(intent)
    else:
        return FALLBACK_RESPONSE


if __name__ == "__main__":
    print("University Chatbot (Type 'quit' to exit)")
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() == 'quit':
            print("Chatbot: Goodbye!")
            break
        reply = chatbot_reply(user_input)
        print(f"Chatbot: {reply}")
