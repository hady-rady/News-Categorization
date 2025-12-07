import re
import joblib
import nltk
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

vectorizer = joblib.load("tfidf_vectorizer.joblib")
model = joblib.load("news_classifier_logreg.joblib")

def clean_text(text: str) -> str:

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def predict_news(text: str):

    clean = clean_text(text)
    X = vectorizer.transform([clean])

    probs = model.predict_proba(X)[0]
    classes = model.classes_

    max_idx = probs.argmax()
    label = classes[max_idx]
    max_prob = float(probs[max_idx])

    probs_dict = {cls: float(p) for cls, p in zip(classes, probs)}

    return label, max_prob, probs_dict


if __name__ == "__main__":
    sample = "The national team won the final match and lifted the trophy."
    lbl, p, probs = predict_news(sample)
    print("Label:", lbl)
    print("Prob:", p)
    print("All probs:", probs)

