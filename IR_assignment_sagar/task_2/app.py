# app.py
from flask import Flask, render_template, request
import pickle
import os
from model import preprocess_text # Import the preprocessing function

app = Flask(__name__)

# Load the trained model and vectorizer
classifier = None
vectorizer = None

try:
    with open('trained_model/classifier.pkl', 'rb') as f:
        classifier = pickle.load(f)
    with open('trained_model/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    print("Model and vectorizer loaded successfully.")
except FileNotFoundError:
    print("Error: Trained model files not found. Please run 'python model.py' first.")
    # Exit or handle gracefully if model not found

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        document_text = request.form['document_text']
        if document_text and classifier and vectorizer:
            # Preprocess the input text
            processed_text = preprocess_text(document_text)

            # Vectorize the preprocessed text
            text_vectorized = vectorizer.transform([processed_text])

            # Make a prediction
            prediction = classifier.predict(text_vectorized)[0]
        else:
            prediction = "Please enter some text."
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)