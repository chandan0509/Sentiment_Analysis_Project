import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import tensorflow_datasets as tfds
import emoji

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

def preprocess_text(text):
    """Clean and preprocess text data, preserving emojis as-is without lemmatization."""
    if isinstance(text, str):
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Extract emojis and their positions
        emoji_positions = []
        for i, c in enumerate(text):
            if c in emoji.EMOJI_DATA:
                emoji_positions.append((i, c))
        
        # Remove non-word, non-space chars
        text = re.sub(r'[^\w\s]', '', text)
        text = text.strip()
        
        # Tokenize the text
        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words('english'))
        tokens = []
        
        # Process regular words
        for word in word_tokenize(text):
            if word.lower() not in stop_words:
                tokens.append(lemmatizer.lemmatize(word.lower()))
        
        # Add emojis as separate tokens
        for _, emoji_char in emoji_positions:
            tokens.append(emoji_char)
        
        return ' '.join(tokens)
    return ''

def main():
    print("Loading IMDB dataset...")
    # Load IMDB dataset
    dataset = tfds.load('imdb_reviews', split='train')
    texts = []
    labels = []
    
    # Convert to lists
    for example in dataset:
        texts.append(example['text'].numpy().decode('utf-8'))
        labels.append(example['label'].numpy())
    
    # Add emoji-only examples
    emoji_examples = [
        ("😍 😊 😄 😁 😂", 1),  # Positive emojis
        ("😡 😠 😤 😫", 0),  # Negative emojis
        ("❤️ 💖 💕 💗", 1),  # Love emojis
        ("😢 😭 😞 😔", 0),  # Sad emojis
        ("👍 👏 🎉 ✨", 1),  # Positive reaction emojis
        ("👎 😒 😑 😕", 0),  # Negative reaction emojis
        ("😍", 1),           # Single positive emoji
        ("😡", 0),           # Single negative emoji
        ("❤️", 1),           # Single love emoji
        ("😢", 0)            # Single sad emoji
    ]
    
    # Add emoji examples to the dataset
    for text, label in emoji_examples:
        texts.append(text)
        labels.append(label)
    
    print(f"Loaded {len(texts)} examples (including emoji examples)")
    
    # Preprocess the texts
    print("Preprocessing texts...")
    processed_texts = [preprocess_text(text) for text in texts]
    
    # Split the data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        processed_texts, labels, test_size=0.2, random_state=42
    )
    
    # Train TF-IDF Vectorizer
    print("Training TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    
    # Train Scaler
    print("Training Scaler...")
    scaler = StandardScaler(with_mean=False)  # TF-IDF is sparse, so we don't center
    X_train_scaled = scaler.fit_transform(X_train_tfidf)
    
    # Train Random Forest
    print("Training Random Forest model...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_scaled, y_train)
    
    # Save the models
    print("Saving models...")
    joblib.dump(rf_model, 'models/random_forest_model.joblib')
    joblib.dump(vectorizer, 'models/tfidf_vectorizer.joblib')
    joblib.dump(scaler, 'models/scaler.joblib')
    
    # Evaluate the model
    print("Evaluating model...")
    X_test_tfidf = vectorizer.transform(X_test)
    X_test_scaled = scaler.transform(X_test_tfidf)
    accuracy = rf_model.score(X_test_scaled, y_test)
    print(f"Model accuracy: {accuracy:.2f}")
    
    # Test emoji-only predictions
    print("\nTesting emoji-only predictions:")
    test_emojis = ["😍", "😡", "❤️", "😢", "👍", "👎"]
    for emoji in test_emojis:
        processed = preprocess_text(emoji)
        vector = vectorizer.transform([processed])
        scaled = scaler.transform(vector)
        pred = rf_model.predict(scaled)[0]
        print(f"Emoji: {emoji} -> Prediction: {'Positive' if pred == 1 else 'Negative'}")

if __name__ == "__main__":
    main() 