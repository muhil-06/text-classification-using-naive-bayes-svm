
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


data = {
    "text": [
        "I love this product",
        "This is the worst thing ever",
        "Absolutely fantastic experience",
        "Not good at all",
        "Very happy with the service",
        "Terrible and disappointing",
        "I am satisfied",
        "Worst purchase ever"
    ],
    "label": [1, 0, 1, 0, 1, 0, 1, 0] 
}

df = pd.DataFrame(data)


X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.3, random_state=42
)


vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
nb_pred = nb_model.predict(X_test_vec)


svm_model = SVC(kernel='linear')
svm_model.fit(X_train_vec, y_train)
svm_pred = svm_model.predict(X_test_vec)


print("----- Naive Bayes -----")
print("Accuracy:", accuracy_score(y_test, nb_pred))
print(classification_report(y_test, nb_pred))

print("\n----- SVM -----")
print("Accuracy:", accuracy_score(y_test, svm_pred))
print(classification_report(y_test, svm_pred))


sample = ["This product is amazing"]
sample_vec = vectorizer.transform(sample)

print("\nNew Sentence Prediction:")
print("Naive Bayes:", nb_model.predict(sample_vec)[0])
print("SVM:", svm_model.predict(sample_vec)[0])