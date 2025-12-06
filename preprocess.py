import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

df = pd.read_csv("news_dataset.csv")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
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

df["clean_text"] = df["text"].apply(clean_text)

df.to_csv("news_dataset_clean.csv", index=False)

print("Done! File saved as news_dataset_clean.csv")

