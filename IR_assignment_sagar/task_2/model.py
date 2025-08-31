# model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re

# Load NLTK data (if not already downloaded)
# nltk.download('punkt')
# nltk.download('stopwords')

# Text Preprocessing Function
def preprocess_text(text):
    text = text.lower() # Lowercasing
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Remove punctuation and numbers
    tokens = word_tokenize(text) # Tokenization
    stop_words = set(stopwords.words('english')) # Remove stopwords
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(filtered_tokens)

def train_model():
    # 1. Load Data
    try:
        df = pd.read_csv('data/documents.csv')
    except FileNotFoundError:
        print("Error: data/documents.csv not found. Please create it with 'text' and 'category' columns.")
        return

    df['processed_text'] = df['text'].apply(preprocess_text)

    # 2. Split Data
    X = df['processed_text']
    y = df['category']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Feature Extraction (TF-IDF)
    vectorizer = TfidfVectorizer(max_features=5000) # Limit features to avoid overfitting
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    # 4. Train Classifier (e.g., Multinomial Naive Bayes or Logistic Regression)
    # classifier = MultinomialNB()
    classifier = LogisticRegression(max_iter=1000) # Increased max_iter for convergence
    classifier.fit(X_train_vectorized, y_train)

    # 5. Evaluate Model
    y_pred = classifier.predict(X_test_vectorized)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2f}")

    # 6. Save Model and Vectorizer
    import os
    if not os.path.exists('trained_model'):
        os.makedirs('trained_model')

    with open('trained_model/classifier.pkl', 'wb') as f:
        pickle.dump(classifier, f)
    with open('trained_model/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)

    print("Model and vectorizer saved successfully to 'trained_model/'")

if __name__ == '__main__':
    train_model()