import pandas as pd
import nltk
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

nltk.download('stopwords')
from nltk.corpus import stopwords

# -----------------------
# 1. DATASET (demo)
# -----------------------
data = {
    "text": [
        "Breaking: Scientists discovered cure for cancer in 3 days",
        "Government announces new education policy",
        "Aliens landed in Vietnam yesterday confirmed by NASA",
        "Stock market rises after economic report",
        "Shocking! Drinking water can make you immortal",
        "Football match ends with a 2-1 victory",
        "Doctors recommend 8 hours of sleep daily",
        "COVID vaccine causes people to turn invisible"
    ],
    "label": [1,0,1,0,1,0,0,1]  # 1 = fake, 0 = real
}

df = pd.DataFrame(data)

# -----------------------
# 2. TEXT PREPROCESSING
# -----------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["text"] = df["text"].apply(clean_text)

# -----------------------
# 3. TRAIN TEST SPLIT
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, random_state=42
)

# -----------------------
# 4. FEATURE EXTRACTION (TF-IDF)
# -----------------------
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------
# 5. MODEL (Logistic Regression - tốt cho text)
# -----------------------
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# -----------------------
# 6. PREDICTION
# -----------------------
y_pred = model.predict(X_test_vec)

# -----------------------
# 7. EVALUATION
# -----------------------
print("=== Fake News Detection Evaluation ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------
# 8. TEST NEW ARTICLE
# -----------------------
test_news = ["NASA confirms humans can live on Mars next year"]
test_vec = vectorizer.transform(test_news)

print("\nPrediction (0=real, 1=fake):", model.predict(test_vec))