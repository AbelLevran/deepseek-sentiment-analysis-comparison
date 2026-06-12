import re
import json
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

def load_slangwords(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', ' ', str(text))
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def lowercase_text(text):
    return text.lower()

def replace_slang_words(text, slangwords):
    words = text.split()
    return ' '.join([slangwords.get(word.lower(), word) for word in words])

def tokenize_text(text):
    custom_phrases = {
        "not good": "not_good",
        "not bad": "not_bad",
        "no problem": "no_problem",
        "don't like": "dont_like",
        "not working": "not_working"
    }
    for phrase, replacement in custom_phrases.items():
        text = text.replace(phrase, replacement)
    return word_tokenize(text)

def remove_stopwords(tokens):
    stopword_list = set(stopwords.words('english'))
    negation_words = {'not', 'cannot', 'no', 'nt'}
    filtered_tokens = [
        word for word in tokens
        if word.lower() not in stopword_list or word.lower() in negation_words
    ]
    return filtered_tokens

def stem_text(tokens):
    stemmer = SnowballStemmer("english")
    return [stemmer.stem(token) for token in tokens]

def join_tokens(tokens):
    return ' '.join(tokens)

def preprocess_pipeline(text, slangwords):
    text = clean_text(text)
    text = lowercase_text(text)
    text = replace_slang_words(text, slangwords)
    tokens = tokenize_text(text)
    tokens = remove_stopwords(tokens)
    tokens = stem_text(tokens)
    return join_tokens(tokens)
