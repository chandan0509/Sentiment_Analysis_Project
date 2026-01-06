import os
import re
import emoji
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template
import joblib
from transformers import pipeline
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter
import matplotlib
matplotlib.use('Agg')  # For servers without a display
import matplotlib.pyplot as plt
import io
import base64
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from wordcloud import WordCloud

# Initialize NLTK components
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Initialize Flask app
app = Flask(__name__)

# Load the Random Forest model, vectorizer, and scaler
rf_model = joblib.load('models/random_forest_model.joblib')
vectorizer = joblib.load('models/tfidf_vectorizer.joblib')
scaler = joblib.load('models/scaler.joblib')

# Load BERT model (DistilBERT) for sentiment analysis
bert_classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# Store the inputs from users
user_inputs = []  # raw text storage
sentiment_counts = {'positive': 0, 'negative': 0}

# For advanced visualization (trend)
sentiment_history = []

# For actionable insights: store each submission's tokens + final sentiment
user_data = []

# Add after the imports
EMOJI_SENTIMENT = {
    # Positive emojis
    '😍': 1, '😊': 1, '😄': 1, '😁': 1, '😃': 1, '😀': 1, '😆': 1, '😅': 1,
    '❤️': 1, '💖': 1, '💕': 1, '💗': 1, '💓': 1, '💘': 1, '💝': 1,
    '👍': 1, '👏': 1, '🎉': 1, '✨': 1, '🌟': 1, '💫': 1, '⭐': 1,
    '😎': 1, '🤗': 1, '🤩': 1, '🥰': 1, '😘': 1, '😗': 1, '😙': 1, '😚': 1,
    '😂': 1,
    
    # Negative emojis
    '😡': 0, '😠': 0, '😤': 0, '😫': 0, '😩': 0, '😢': 0, '😭': 0, '😞': 0,
    '😔': 0, '😕': 0, '😟': 0, '😣': 0, '😖': 0, '😫': 0, '😩': 0,
    '👎': 0, '😒': 0, '😑': 0, '😕': 0, '😤': 0, '😠': 0, '😡': 0,
    '😪': 0, '😴': 0, '😷': 0, '🤒': 0, '🤕': 0, '🤢': 0, '🤮': 0
}

# ------------------------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------------------------

def tokenize_text(text):
    """
    Returns a list of normalized tokens (lowercased, lemmatized, stopwords removed),
    including emojis as tokens. Emojis are preserved as-is without lemmatization.
    Handles contractions and internet slang.
    """
    if isinstance(text, str):
        # Dictionary for contractions
        contractions = {
            "can't": "cannot", "won't": "will not", "n't": "not",
            "i'm": "i am", "you're": "you are", "he's": "he is",
            "she's": "she is", "it's": "it is", "we're": "we are",
            "they're": "they are", "i've": "i have", "you've": "you have",
            "we've": "we have", "they've": "they have", "i'd": "i would",
            "you'd": "you would", "he'd": "he would", "she'd": "she would",
            "we'd": "we would", "they'd": "they would", "i'll": "i will",
            "you'll": "you will", "he'll": "he will", "she'll": "she will",
            "we'll": "we will", "they'll": "they will"
        }
        
        # Dictionary for internet slang
        slang = {
            "lol": "laugh", "omg": "amazing", "brb": "back",
            "idk": "know", "u": "you", "r": "are",
            "ur": "your", "thx": "thanks", "ty": "thank you",
            "np": "welcome", "yw": "welcome", "pls": "please",
            "plz": "please", "tho": "though", "thru": "through",
            "k": "okay", "ok": "okay", "yep": "yes",
            "nope": "no", "nah": "no", "yeah": "yes",
            "yup": "yes", "gonna": "going to", "wanna": "want to",
            "gotta": "got to", "lemme": "let me", "gimme": "give me",
            "smh": "disappointed", "tbh": "honestly", "imo": "opinion",
            "imho": "opinion", "afaik": "know", "afaict": "appears",
            "afk": "away", "asap": "soon", "atm": "now",
            "b4": "before", "b/c": "because", "b/c": "because",
            "b4n": "bye", "bbl": "back", "bbs": "back",
            "bfn": "bye", "bff": "friend", "btw": "by the way",
            "cya": "see you", "diy": "yourself", "dm": "message",
            "dnd": "disturb", "dunno": "know", "d/w": "don't worry",
            "eod": "end", "eom": "end", "f2f": "face to face",
            "fwiw": "worth", "fyi": "information", "gg": "good game",
            "gj": "good job", "gl": "good luck", "glhf": "good luck",
            "gn": "good night", "gratz": "congratulations", "gtg": "got to go",
            "g2g": "got to go", "hmu": "hit me up", "hth": "hope this helps",
            "icymi": "case you missed it", "idc": "care", "idgaf": "care",
            "ikr": "know right", "ily": "love you", "imho": "opinion",
            "imo": "opinion", "irl": "real life", "istg": "swear",
            "jic": "case", "jk": "joking", "jsyk": "know",
            "lmao": "laugh", "lmfao": "laugh", "lol": "laugh",
            "luv": "love", "mfw": "face when", "mrw": "reaction when",
            "nbd": "big deal", "nvm": "never mind", "nw": "no worries",
            "omg": "oh my god", "omw": "on my way", "oof": "ouch",
            "op": "original poster", "otp": "one true pairing", "pov": "point of view",
            "ppl": "people", "prob": "probably", "probs": "probably",
            "qotd": "quote of the day", "rip": "rest in peace", "rofl": "laugh",
            "roflmao": "laugh", "smh": "shake my head", "srsly": "seriously",
            "ssdd": "same stuff different day", "tbh": "to be honest", "tbt": "throwback",
            "tfti": "thanks for the information", "tgif": "thank god it's friday", "thx": "thanks",
            "tia": "thanks in advance", "til": "today i learned", "tl;dr": "too long didn't read",
            "tmi": "too much information", "ttyl": "talk to you later", "ty": "thank you",
            "tyt": "take your time", "tyvm": "thank you very much", "ur": "your",
            "u": "you", "w/": "with", "w/o": "without",
            "w8": "wait", "wb": "welcome back", "wfh": "work from home",
            "wya": "where you at", "wyd": "what you doing", "wywh": "wish you were here",
            "yolo": "you only live once", "yep": "yes", "yup": "yes",
            "yw": "you're welcome"
        }
        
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
        for word in word_tokenize(text.lower()):
            # Handle contractions
            if word in contractions:
                expanded = contractions[word].split()
                tokens.extend([lemmatizer.lemmatize(w) for w in expanded if w.lower() not in stop_words])
            # Handle internet slang
            elif word in slang:
                tokens.append(lemmatizer.lemmatize(slang[word]))
            # Handle regular words
            elif word.lower() not in stop_words:
                tokens.append(lemmatizer.lemmatize(word.lower()))
        
        # Add emojis as separate tokens
        for _, emoji_char in emoji_positions:
            tokens.append(emoji_char)
        
        return tokens
    return []

def preprocess_text_rf(text, vectorizer, scaler):
    """
    Preprocess text for Random Forest:
      1) tokenize & clean,
      2) transform with vectorizer,
      3) scale the vector.
    Returns both scaled_vector and the token list.
    """
    tokens = tokenize_text(text)
    clean_text = ' '.join(tokens)
    tfidf_vector = vectorizer.transform([clean_text])
    scaled_vector = scaler.transform(tfidf_vector)
    return scaled_vector, tokens

def get_bert_prediction(text):
    """ Get label + score from BERT sentiment analysis pipeline. """
    result = bert_classifier(text)
    # Format: [{'label': 'POSITIVE'/'NEGATIVE', 'score': 0.999...}]
    return result[0]['label'], result[0]['score']

def get_rf_prediction(text):
    """ Get label from Random Forest. (Optionally can get probabilities if needed.) """
    rf_input, _ = preprocess_text_rf(text, vectorizer, scaler)
    return rf_model.predict(rf_input)[0]

def combine_predictions(bert_label, rf_label):
    """
    Combine predictions from BERT and Random Forest models.
    Override predictions for known positive internet slang terms.
    """
    # List of known positive internet slang terms
    positive_slang = {'lol', 'lmao', 'lmfao', 'rofl', 'roflmao', 'haha', 'hehe'}
    
    # Check if the text contains any positive slang terms
    text = request.form['text'].lower()
    if any(slang in text for slang in positive_slang):
        return 'POSITIVE'
    
    # Otherwise, prefer BERT's label
    return bert_label

def get_emoji_sentiment(text):
    """Get sentiment score for emoji-only text."""
    emojis = [c for c in text if c in emoji.EMOJI_DATA]
    if not emojis:
        return None
    
    # If all characters are emojis, use emoji sentiment
    if all(c in emoji.EMOJI_DATA for c in text.strip()):
        scores = [EMOJI_SENTIMENT.get(e, 0.5) for e in emojis]
        avg_score = sum(scores) / len(scores)
        return 'POSITIVE' if avg_score > 0.5 else 'NEGATIVE'
    return None

# ------------------------------------------------------------------------------
# Trending Topics
# ------------------------------------------------------------------------------

def extract_trending_topics(text_data):
    """
    Aggregates tokens from all user inputs to find the top 10 frequent words,
    excluding trivial words like "good" or "bad".
    """
    exclude_words = {"good", "bad"}  # Example trivial words
    all_tokens = []

    for text in text_data:
        tokens = tokenize_text(text)
        # Filter out trivial words
        filtered_tokens = [t for t in tokens if t not in exclude_words]
        all_tokens.extend(filtered_tokens)

    # Count frequencies and return top 10
    word_counts = Counter(all_tokens)
    return word_counts.most_common(10)

# ------------------------------------------------------------------------------
# Actionable Insights
# ------------------------------------------------------------------------------

def get_actionable_insights(user_data, threshold=3, ratio_threshold=0.7):
    """
    Identify topics that are mentioned frequently with negative sentiment.
    Example rule:
    - A word is "actionable" if it appears >= `threshold` times in negative submissions
    - AND at least `ratio_threshold` fraction of the time, it's negative.
    """
    negative_counts = Counter()
    positive_counts = Counter()

    # Tally how often each token appears in negative vs. positive text
    for entry in user_data:
        tokens = entry["tokens"]
        if entry["final_prediction"].upper() == "NEGATIVE":
            negative_counts.update(tokens)
        else:
            positive_counts.update(tokens)

    insights = []
    for word, neg_count in negative_counts.items():
        pos_count = positive_counts[word]
        total_count = neg_count + pos_count
        neg_ratio = neg_count / total_count if total_count > 0 else 0

        if neg_count >= threshold and neg_ratio >= ratio_threshold:
            message = (
                f"'{word}' is frequently mentioned negatively "
                f"({neg_count} times, {int(neg_ratio*100)}% negative). "
                "Investigate possible issues or improvements."
            )
            insights.append(message)

    return insights

# ------------------------------------------------------------------------------
# Graph generation
# ------------------------------------------------------------------------------

def generate_sentiment_graph():
    """Generate a bar chart showing positive vs. negative sentiment counts."""
    fig, ax = plt.subplots()
    ax.bar(sentiment_counts.keys(), sentiment_counts.values(), color=['green', 'red'])
    ax.set_xlabel('Sentiment')
    ax.set_ylabel('Count')
    ax.set_title('Sentiment Distribution')

    # Convert plot to PNG image
    img = io.BytesIO()
    FigureCanvas(fig).print_png(img)
    img.seek(0)
    graph_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close(fig)
    return graph_url

def generate_sentiment_trend_graph():
    """
    Example line chart showing "positive probability" over time, 
    using BERT's confidence score stored in `sentiment_history`.
    """
    times = [i+1 for i in range(len(sentiment_history))]
    scores = []
    for data in sentiment_history:
        # If label is POSITIVE, use the direct score; if NEGATIVE, invert it
        if data["bert_label"].upper() == "POSITIVE":
            scores.append(data["bert_score"])
        else:
            scores.append(1 - data["bert_score"])

    fig, ax = plt.subplots()
    ax.plot(times, scores, marker='o', linestyle='-', color='blue')
    ax.set_xlabel('Submission #')
    ax.set_ylabel('Positive Probability')
    ax.set_title('Sentiment Trend Over Time (BERT)')

    # Convert plot to PNG
    img = io.BytesIO()
    FigureCanvas(fig).print_png(img)
    img.seek(0)
    graph_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close(fig)
    return graph_url

# ------------------------------------------------------------------------------
# Word Cloud Generation
# ------------------------------------------------------------------------------

def generate_word_cloud(user_inputs):
    """
    Generates a word cloud image (base64-encoded) from the tokens of all user inputs.
    We reuse the same tokenization approach, but you can also directly use the
    raw text if you prefer.
    """
    all_tokens = []

    # Use the same tokenization for consistency
    for text in user_inputs:
        # Tokenize and remove "good"/"bad" as done in trending topics
        tokens = tokenize_text(text)
        tokens = [t for t in tokens if t not in {"good", "bad"}]
        all_tokens.extend(tokens)

    if not all_tokens:
        return None  # If no tokens, return None to handle gracefully

    # Create a single string for the word cloud
    text_for_cloud = ' '.join(all_tokens)

    try:
        # Generate the word cloud
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text_for_cloud)

        # Convert to PNG image in memory
        fig = plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')

        img = io.BytesIO()
        FigureCanvas(fig).print_png(img)
        img.seek(0)
        wordcloud_url = base64.b64encode(img.getvalue()).decode('utf8')
        plt.close(fig)
        return wordcloud_url
    except ValueError:
        # Handle case where there are no words to generate cloud
        return None

# ------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']

    # Check for emoji-only input first
    emoji_sentiment = get_emoji_sentiment(text)
    if emoji_sentiment:
        final_prediction = emoji_sentiment
        bert_score = 1.0  # High confidence for emoji-only
    else:
        # Get predictions for regular text
        bert_label, bert_score = get_bert_prediction(text)
        rf_label = get_rf_prediction(text)
        final_prediction = combine_predictions(bert_label, rf_label)

    # Update sentiment counts
    if final_prediction.upper() == 'POSITIVE':
        sentiment_counts['positive'] += 1
    else:
        sentiment_counts['negative'] += 1

    # For advanced visualization (trend)
    sentiment_history.append({
        "bert_label": final_prediction,
        "bert_score": bert_score,
        "rf_label": final_prediction
    })

    # Store the user input (raw text)
    user_inputs.append(text)

    # Also store tokens + final sentiment for actionable insights
    _, tokens = preprocess_text_rf(text, vectorizer, scaler)
    user_data.append({
        "text": text,
        "tokens": tokens,
        "final_prediction": final_prediction
    })

    # Generate outputs
    trending_topics = extract_trending_topics(user_inputs)
    sentiment_graph = generate_sentiment_graph()
    sentiment_trend_graph = generate_sentiment_trend_graph()
    actionable_insights = get_actionable_insights(user_data)

    # Generate word cloud
    word_cloud_image = generate_word_cloud(user_inputs)

    return render_template(
        'index.html',
        prediction=final_prediction,
        text=text,
        trending_topics=trending_topics,
        sentiment_graph=sentiment_graph,
        sentiment_trend_graph=sentiment_trend_graph,
        actionable_insights=actionable_insights,
        word_cloud_image=word_cloud_image
    )

@app.route('/about')
def about():
    """
    Render the About Us page.
    """
    return render_template('about.html')

@app.route('/contact')
def contact():
    """
    Render the Contact page.
    """
    return render_template('contact.html')

if __name__ == '__main__':
    app.run(debug=True)
