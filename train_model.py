import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = joblib.load("tfidf_data.joblib")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

model = LogisticRegression(
    max_iter=1000,
    n_jobs=-1,
    class_weight=None
)

print("Training model...")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")

print("\nClassification report:")
print(classification_report(y_test, y_pred))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, "news_classifier_logreg.joblib")
print("\nModel saved as news_classifier_logreg.joblib")
