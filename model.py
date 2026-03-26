import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

print("STARTING PROGRAM")

# Download stopwords
nltk.download('stopwords')

# 🔹 Load dataset
data = pd.read_csv("data.csv")
print("Data loaded")

# 🔹 Use more data (better accuracy)
data = data.head(20000)
print("Using first 20000 rows")

# 🔹 Remove missing values
data = data.dropna()
print("Null values removed")

# 🔹 Convert labels (0 → negative, 1 → positive)
data['label'] = data['label'].map({
    0: 'negative',
    1: 'positive'
})
print("Labels converted")

# 🔹 Load stopwords once (FAST)
stop_words = set(stopwords.words('english'))

# 🔹 Clean text function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# 🔹 Apply cleaning
data['clean_text'] = data['text'].apply(clean_text)
print("Text cleaned")

# 🔹 TF-IDF vectorizer (IMPROVED)
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X = vectorizer.fit_transform(data['clean_text'])
print("Text vectorized")

# 🔹 Encode labels
le = LabelEncoder()
y = le.fit_transform(data['label'])
print("Labels encoded")

# 🔹 Train model (better than Naive Bayes)
model = LogisticRegression(max_iter=200)
model.fit(X, y)
print("Model trained")

# 🔥 HYBRID PREDICTION FUNCTION (FINAL FIX)
def predict_sentiment(text):
    text_clean = clean_text(text)

    # 🔥 Emotion keywords
    emotion_map = {
        "happy": ["happy", "joy", "love", "excited", "great", "amazing"],
        "sad": ["sad", "depressed", "unhappy", "cry", "bad"],
        "angry": ["angry", "mad", "hate", "furious", "annoyed"],
        "fear": ["fear", "scared", "afraid", "terrified", "nervous"]
    }

    # 🔹 Check emotions first
    for emotion, words in emotion_map.items():
        for word in words:
            if word in text_clean:
                return emotion

    # 🔹 Fallback to ML model
    vector = vectorizer.transform([text_clean])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        return "happy"
    else:
        return "sad"
    # 🔹 ML prediction
    vector = vectorizer.transform([text_clean])
    prediction = model.predict(vector)
    return le.inverse_transform(prediction)[0]

# 🔹 Test outputs
print("Model Loaded Successfully")
print("Test 1:", predict_sentiment("I love this movie"))
print("Test 2:", predict_sentiment("I am very sad"))
print("Test 3:", predict_sentiment("This is terrible"))