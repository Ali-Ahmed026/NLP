import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources if not already present
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Initialize stopwords and lemmatizer
STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()


def to_lowercase(text):
    """
    Convert text to all lowercase characters.
    """
    return text.lower()


def remove_punctuation(text):
    """
    Remove punctuation using regex.
    """
    return re.sub(r'[^\w\s]', '', text)


def tokenize(text):
    """
    Tokenize text into words using NLTK (bypassing punkt_tab issue, forcing English).
    """
    # Load the canonical English sentence tokenizer directly, then tokenize sentences and words.
    sent_tokenizer = nltk.data.load('tokenizers/punkt/english.pickle')
    tokens = []
    for sent in sent_tokenizer.tokenize(text):
        tokens.extend(word_tokenize(sent, language='english'))
    return tokens


def remove_stopwords(tokens):
    """
    Remove stopwords from the list of tokens.
    """
    return [token for token in tokens if token not in STOPWORDS]


def lemmatize(tokens):
    """
    Lemmatize each token using WordNetLemmatizer.
    """
    return [LEMMATIZER.lemmatize(token) for token in tokens]


def preprocess(text):
    """
    Complete preprocessing pipeline: lowercasing,
    punctuation removal, tokenization, stopword removal, and lemmatization.
    Returns a list of clean tokens.
    """
    text = to_lowercase(text)                           # Step 1: Lowercasing
    text = remove_punctuation(text)                     # Step 2: Remove punctuation
    tokens = tokenize(text)                             # Step 3: Tokenize
    tokens = remove_stopwords(tokens)                   # Step 4: Remove stopwords
    tokens = lemmatize(tokens)                          # Step 5: Lemmatization
    return tokens

