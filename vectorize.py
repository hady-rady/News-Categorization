import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

df = pd.read_csv("news_dataset_clean.csv")

print("Columns:", df.columns)
print("Number of rows:", len(df))

X_text = df["clean_text"]
y = df["label"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train size:", len(X_train_text))
print("Test size:", len(X_test_text))

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=20000,
    min_df=5,
    max_df=0.85
)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

joblib.dump(vectorizer, "tfidf_vectorizer.joblib")

joblib.dump(
    {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train.values,
        "y_test": y_test.values,
    },
    "tfidf_data.joblib"
)

print("Saved tfidf_vectorizer.joblib and tfidf_data.joblib")
