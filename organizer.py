import os
import shutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    # Technology
    "machine learning artificial intelligence neural networks",
    "software development programming python coding",
    "computer technology internet cloud computing",

    # Finance
    "bank account transaction loan credit",
    "investment tax finance money",
    "stocks trading mutual funds equity",

    # Health
    "doctor hospital health medicine treatment",
    "fitness exercise diet nutrition",
    "mental health therapy stress anxiety",

    # Education
    "university education exam syllabus curriculum",
    "online courses learning teaching students",
    "homework assignment research study",

    # Sports
    "cricket football match tournament score",
    "gym workout strength training fitness",
    "olympics athletics sports competition",

    # Legal
    "court case legal notice lawyer law",
    "contract agreement terms conditions",
    "property dispute lawsuit hearing",

    # Travel
    "flight booking hotel reservation travel",
    "tourism vacation trip itinerary",
    "passport visa immigration airport",

    # Entertainment
    "movie film cinema review",
    "music concert album artist",
    "gaming esports video games",

    # Business
    "startup business strategy growth",
    "marketing sales revenue profit",
    "company meeting project management",

    # Science
    "scientific research experiment analysis",
    "physics chemistry biology concepts",
    "space astronomy nasa telescope"
]

labels = [
    "Technology", "Technology", "Technology",
    "Finance", "Finance", "Finance",
    "Health", "Health", "Health",
    "Education", "Education", "Education",
    "Sports", "Sports", "Sports",
    "Legal", "Legal", "Legal",
    "Travel", "Travel", "Travel",
    "Entertainment", "Entertainment", "Entertainment",
    "Business", "Business", "Business",
    "Science", "Science", "Science"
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
