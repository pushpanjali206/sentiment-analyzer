import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder

# Download stopwords (only first time)
nltk.download('stopwords')

# 🔹 Load dataset
data = pd.read_csv("data.csv")

# 🔹 Convert numeric labels (0,1) to text
data['label'] = data['label'].map({
    0: 'negative',
    1: 'positive'
})

# 🔹 Remove missing values (important)
data = data.dropna()

# 🔹 Clean text function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.split()
    text = [word for word in text if word not in stopwords.words('english')]
    return " ".join(text)

# 🔹 Apply cleaning
data['clean_text'] = data['text'].apply(clean_text)

# 🔹 Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['clean_text'])

# 🔹 Encode labels
le = LabelEncoder()
y = le.fit_transform(data['label'])

# 🔹 Train model
model = MultinomialNB()
model.fit(X, y)

# 🔹 Prediction function
def predict_sentiment(text):
    text = clean_text(text)
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)
    return le.inverse_transform(prediction)[0]

# 🔹 Run test only when file is executed directly
print("Model Loaded Successfully")

print("Test 1:", predict_sentiment("I love this movie"))
print("Test 2:", predict_sentiment("This is very bad"))