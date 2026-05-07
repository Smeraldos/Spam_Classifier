import streamlit as st
import pandas as pd
import nltk
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Download stopwords once
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# Load stopwords ONCE (important fix)
stop_words = set(stopwords.words('english'))

# Load dataset
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', names=["label", "message"])

# Clean text
def clean_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df["cleaned"] = df["message"].apply(clean_text)

# Vectorize
vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(df["cleaned"])
y = df["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Prediction function
def predict_spam(msg):
    msg_clean = clean_text(msg)
    msg_vec = vectorizer.transform([msg_clean])
    return model.predict(msg_vec)[0]

# ---------------- UI ---------------- #

st.title("Spam Classifier")

user_input = st.text_area("Enter your message:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message")
    else:
        result = predict_spam(user_input)

        if result == "spam":
            st.error("This is SPAM")
        else:
            st.success("This is NOT spam")