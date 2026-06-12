import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import os

def train_model(data_path, model_save_path):
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # Check if final_clean_text and sentiment exist
    if 'final_clean_text' not in df.columns or 'sentiment' not in df.columns:
        raise ValueError("Data must contain 'final_clean_text' and 'sentiment' columns")

    df = df.dropna(subset=['final_clean_text', 'sentiment'])
    
    X = df['final_clean_text']
    y = df['sentiment']

    print("Vectorizing text...")
    tfidf_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
    X_tfidf = tfidf_vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training SVM Model...")
    svm_model = SVC(kernel='linear', class_weight='balanced', C=1)
    svm_model.fit(X_train, y_train)

    print("Evaluating Model...")
    y_pred = svm_model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print(f"Saving models to {model_save_path}...")
    os.makedirs(model_save_path, exist_ok=True)
    joblib.dump(svm_model, os.path.join(model_save_path, 'svm_model.joblib'))
    joblib.dump(tfidf_vectorizer, os.path.join(model_save_path, 'tfidf_vectorizer.joblib'))
    print("Models saved successfully.")

if __name__ == "__main__":
    DATA_PATH = "../dataset/hasil_preprocessing_data.csv"
    # Note: If hasil_preprocessing_data.csv doesn't exist, we should probably run the pipeline
    # But since this is a demonstration, we provide the paths
    MODEL_PATH = "../models"
    
    if os.path.exists(DATA_PATH):
        train_model(DATA_PATH, MODEL_PATH)
    else:
        print(f"File {DATA_PATH} not found. Please run preprocessing first or use the correct file.")
