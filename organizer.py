import os
import shutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    "machine learning artificial intelligence neural networks",
    "deep learning data science python",
    "bank account transaction loan credit",
    "investment tax finance money",
    "doctor hospital health medicine treatment",
    "fitness exercise diet nutrition",
    "software development programming coding",
    "computer technology internet cloud"
]

labels = [
    "Technology",
    "Technology",
    "Finance",
    "Finance",
    "Health",
    "Health",
    "Technology",
    "Technology"
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

def organize_files(folder_path):
    for file in os.listdir(folder_path):
        if file.endswith(".txt"):
            file_path = os.path.join(folder_path, file)

            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            transformed = vectorizer.transform([content])
            prediction = model.predict(transformed)[0]

            target_folder = os.path.join(folder_path, prediction)
            os.makedirs(target_folder, exist_ok=True)

            shutil.move(file_path, os.path.join(target_folder, file))
            print(f"Moved '{file}' → {prediction}")

if __name__ == "__main__":
    organize_files("data/sample_files")
