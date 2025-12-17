# University Chatbot (Intent-based, NLP, Streamlit)

## Project Overview
This is an intent-based university chatbot built in Python. It helps answer common queries about admissions, scholarships, fees, courses, staff, campus, and more. The chatbot uses a machine learning pipeline to classify user intent and return appropriate responses, all delivered through an interactive Streamlit web UI.

## NLP Pipeline
The core steps in text understanding and intent classification are:

1. **Preprocessing** (in `preprocess.py`):
    - Lowercasing
    - Punctuation removal
    - Tokenization (NLTK)
    - Stopword removal (NLTK)
    - Lemmatization (NLTK)
2. **Vectorization**: Uses TF-IDF to convert cleaned queries into numeric features.
3. **Classification**: Logistic Regression predicts the intent of a user’s query.
4. **Response Mapping**: The detected intent is mapped to a relevant canned response found in `data/intents.csv`.

## Tools and Libraries
- **Python 3.8+**
- **Streamlit** — For the chat UI web interface
- **pandas** — For handling CSV data
- **scikit-learn** — For machine learning (TF-IDF, Logistic Regression)
- **nltk** — For NLP preprocessing
- **pickle** — For saving/loading models

## How to Run the Project
1. **Install dependencies** (ideally in a virtual environment):

```bash
pip install -r requirements.txt
```

2. **Preprocess and train the model:**

```bash
python train.py
```

3. **(Optional) Evaluate model performance:**

```bash
python evaluate.py
```

4. **Run the chatbot (CLI/demo mode):**

```bash
python chatbot.py
```

5. **Run the web app:**

```bash
streamlit run app.py
```

6. **Ask any university-related question!**

---

*Project structure, training data, and model pipeline are easy to modify for more advanced use-cases or to integrate a real-time backend.*
