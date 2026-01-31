import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only required columns
df = df[["v1", "v2"]]
df.columns = ["label", "message"]

# Convert labels to numbers
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Convert text to numeric features
vectorizer = CountVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["message"])
y = df["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# User testing loop
while True:
    user_input = input("\nEnter a message (or type exit): ")
    if user_input.lower() == "exit":
        break

    user_vector = vectorizer.transform([user_input])
    prediction = model.predict(user_vector)

    if prediction[0] == 1:
        print("Prediction: SPAM ❌")
    else:
        print("Prediction: NOT SPAM ✅")
