import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib

# Ensure stopwords are available
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = [word for word in text.split() if word not in stop_words]
    return ' '.join(text)

def main():
    print("Loading dataset...")
    df = pd.read_csv("fake_job_postings.csv")
    
    print("Preprocessing text...")
    text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    df[text_columns] = df[text_columns].fillna(' ')
    
    # Fill remaining required textual/categorical columns to prevent issues if we wanted to use them
    df['location'] = df['location'].fillna('Unknown')
    df['department'] = df['department'].fillna('Unknown')
    
    # Combine text columns into a single feature
    df['text'] = df[text_columns].apply(lambda x: ' '.join(x), axis=1)
    
    # Apply preprocessing to the combined text
    df['text'] = df['text'].apply(preprocess_text)
    
    print("Extracting features with TF-IDF...")
    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(df['text']).toarray()
    y = df['fraudulent'].values
    
    print("Training Random Forest Classifier (this may take a minute)...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X, y)
    
    # In a real scenario we'd do a train_test_split and evaluate here, but the notebook already did EDA.
    # We are just generating the production model.
    print(f"Model trained. Accuracy on entire dataset: {clf.score(X, y):.4f}")
    
    print("Saving model and vectorizer...")
    joblib.dump(tfidf, "vectorizer.joblib")
    joblib.dump(clf, "model.joblib")
    print("Done! model.joblib and vectorizer.joblib have been created.")

if __name__ == "__main__":
    main()
