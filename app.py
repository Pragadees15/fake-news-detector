from flask import Flask, render_template, request, jsonify
import re
import pandas as pd
import numpy as np
import cudf
import cuml
from cuml.feature_extraction.text import TfidfVectorizer as CuTfidfVectorizer
from cuml.naive_bayes import MultinomialNB as CuMultinomialNB
from sklearn.model_selection import train_test_split
import random
from collections import Counter
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string
import os
import cupy as cp

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

app = Flask(__name__)

# Initialize model and vectorizer
vectorizer = CuTfidfVectorizer(max_features=5000, stop_words='english')
model = CuMultinomialNB()

# Global variables
model_trained = False
true_news = None
fake_news = None
feature_names = None  # Store feature names globally

def load_and_train_model():
    global model_trained, true_news, fake_news, feature_names
    try:
        print("Starting model training process...")
        
        # Check if data files exist
        if not os.path.exists('True.csv') or not os.path.exists('Fake.csv'):
            raise FileNotFoundError("Required CSV files not found. Please ensure True.csv and Fake.csv are in the current directory.")
        
        print("Reading CSV files...")
        # Read CSV files with explicit dtype for text columns
        true_news = cudf.read_csv('True.csv', dtype={'text': 'str', 'title': 'str', 'subject': 'str'})
        fake_news = cudf.read_csv('Fake.csv', dtype={'text': 'str', 'title': 'str', 'subject': 'str'})
        
        print(f"Loaded {len(true_news)} true news articles and {len(fake_news)} fake news articles")
        
        # Add labels
        true_news['label'] = 1  # Real news
        fake_news['label'] = 0  # Fake news
        
        # Combine datasets
        df = cudf.concat([true_news, fake_news]).reset_index(drop=True)
        
        print("Cleaning text data...")
        # Clean text
        df['text'] = df['text'].str.lower()
        df['text'] = df['text'].str.replace(r'\W', ' ', regex=True)
        df['text'] = df['text'].str.replace(r'\s+', ' ', regex=True)
        df['text'] = df['text'].str.strip()
        
        # Convert text column to string type explicitly
        df['text'] = df['text'].astype('str')
        
        print("Vectorizing text data...")
        # First vectorize the text data
        X_vectorized = vectorizer.fit_transform(df['text'])
        y = df['label'].values
        
        # Store feature names
        feature_names = vectorizer.get_feature_names().to_pandas().tolist()
        
        print("Splitting data...")
        # Use scikit-learn's train_test_split for sparse matrices
        X_train, X_test, y_train, y_test = train_test_split(
            X_vectorized, 
            y, 
            test_size=0.2, 
            random_state=42
        )
        
        # Convert to cupy arrays for cuML
        X_train_cp = cp.sparse.csr_matrix(X_train)
        X_test_cp = cp.sparse.csr_matrix(X_test)
        y_train_cp = cp.array(y_train)
        y_test_cp = cp.array(y_test)
        
        print("Training model...")
        # Train model
        model.fit(X_train_cp, y_train_cp)
        
        # Set model as trained
        model_trained = True
        
        print("Model trained successfully!")
        print(f"Training accuracy: {model.score(X_train_cp, y_train_cp):.4f}")
        print(f"Testing accuracy: {model.score(X_test_cp, y_test_cp):.4f}")
        
        return True
        
    except Exception as e:
        import traceback
        print(f"Error in model training: {str(e)}")
        print("Full traceback:")
        print(traceback.format_exc())
        model_trained = False
        return False

# Try to load and train the model at startup
load_and_train_model()

def extract_patterns(text):
    """Extract patterns that might indicate fake news"""
    patterns = {
        'excessive_caps': len(re.findall(r'[A-Z]{3,}', text)) / len(text.split()),
        'exclamation_marks': text.count('!') / len(text.split()),
        'question_marks': text.count('?') / len(text.split()),
        'numbers': len(re.findall(r'\d+', text)) / len(text.split()),
        'urls': len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)),
        'emoticons': len(re.findall(r'[:;=]-?[)(/\\|pPoO]', text))
    }
    return patterns

def analyze_sentiment_patterns(text):
    """Analyze sentiment patterns in the text"""
    tokens = word_tokenize(text.lower())
    stop_words = set(stopwords.words('english'))
    
    # Remove stopwords and punctuation
    words = [word for word in tokens if word not in stop_words and word not in string.punctuation]
    
    # Count word frequencies
    word_freq = Counter(words)
    
    # Calculate basic statistics
    stats = {
        'unique_words': len(set(words)),
        'total_words': len(words),
        'avg_word_length': sum(len(word) for word in words) / len(words) if words else 0,
        'most_common_words': dict(word_freq.most_common(5))
    }
    return stats

def clean_text(text):
    # Convert to string if not already
    if not isinstance(text, str):
        text = str(text)
    
    # Apply cleaning
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/generate-news', methods=['GET'])
def generate_news():
    try:
        if true_news is None or fake_news is None:
            return jsonify({'error': 'Datasets not loaded properly'}), 500
            
        # Randomly choose between true and fake news
        is_true = random.choice([True, False])
        dataset = true_news if is_true else fake_news
        
        if len(dataset) == 0:
            return jsonify({'error': 'Dataset not loaded properly'}), 500
            
        # Get a random article
        random_article = dataset.sample(n=1)
        
        # Convert to pandas for easier handling
        random_article_pd = random_article.to_pandas()
        
        # Extract content using pandas
        title = random_article_pd['title'].iloc[0]
        text = random_article_pd['text'].iloc[0]
        subject = random_article_pd['subject'].iloc[0] if 'subject' in random_article_pd.columns else 'General News'
        
        # Ensure all values are strings
        title = str(title) if title is not None else 'No title available'
        text = str(text) if text is not None else 'No text available'
        subject = str(subject) if subject is not None else 'General News'
        
        return jsonify({
            'title': title,
            'text': text,
            'type': 'Real' if is_true else 'Fake',
            'subject': subject
        })
    except Exception as e:
        print(f"Error in generate_news: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if not model_trained:
            # Try to retrain the model if it's not trained
            if not load_and_train_model():
                return jsonify({'error': 'Model training failed. Please check the server logs for details.'}), 500
            
        data = request.get_json()
        text = data['text']
        
        # Clean text
        processed_text = clean_text(text)
        
        # Create a cudf Series for the text
        text_series = cudf.Series([processed_text])
        
        # Transform text using GPU-accelerated vectorizer
        text_vectorized = vectorizer.transform(text_series)
        
        # Convert to cupy sparse matrix
        text_vectorized_cp = cp.sparse.csr_matrix(text_vectorized)
        
        # Get prediction and probabilities
        prediction = model.predict(text_vectorized_cp)[0]
        probabilities = model.predict_proba(text_vectorized_cp)[0]
        
        # Get feature importance using stored feature names
        feature_scores = text_vectorized.toarray()[0]
        
        # Create a list of important features (words) and their scores
        important_features = []
        for name, score in zip(feature_names, feature_scores):
            if score > 0:  # Only include features that appear in the text
                important_features.append({
                    'word': name,
                    'score': float(score)
                })
        
        # Sort by score and get top 10
        important_features.sort(key=lambda x: x['score'], reverse=True)
        top_features = important_features[:10]
        
        # Extract real-time patterns
        patterns = extract_patterns(text)
        sentiment_stats = analyze_sentiment_patterns(text)
        
        result = {
            'prediction': 'Real' if prediction == 1 else 'Fake',
            'confidence': float(max(probabilities)) * 100,
            'important_features': top_features,
            'content_analysis': {
                'patterns': patterns,
                'sentiment_stats': sentiment_stats
            }
        }
        return jsonify(result)
    except Exception as e:
        import traceback
        print(f"Error in prediction: {str(e)}")
        print("Full traceback:")
        print(traceback.format_exc())
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False) 