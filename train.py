import pandas as pd  #data handling
import numpy as np   #data handling
import seaborn as sns #visualisation
import matplotlib.pyplot as plt #visualisation
from sklearn.model_selection import train_test_split #pre-ptocessing,modeling evaluation
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib #save trained model inorder to load easily in stramlit app
import os #create directoreies


# STEP 1: LOAD DATA

df = pd.read_csv("spam_ham_dataset.csv")

print("⏳Dataset loaded successfully!⏳")
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- First 5 Rows ---")
print(df.head())

# Remove first column if unnecessary (like ID)
df = df.iloc[:, 1:]
print("\n Removed first column. Remaining columns:", df.columns.tolist())

# STEP 2: BASIC EDA

print("\n--- Dataset Shape ---")
print(df.shape)

# Automatically detect text and target columns
text_col = None
target_col = None
for col in df.columns:
    if df[col].dtype == 'object' and len(df[col].unique()) > 20:
        text_col = col
    elif df[col].nunique() <= 5:
        target_col = col

if not text_col:
    text_col = df.columns[0]
if not target_col:
    target_col = df.columns[-1]

print(f"\nDetected Text Column: {text_col}")
print(f"Detected Target Column: {target_col}")

# Drop missing rows
df.dropna(subset=[text_col, target_col], inplace=True)

# Target distribution
print("\n--- Target Distribution ---")
print(df[target_col].value_counts())
sns.countplot(x=df[target_col])
plt.title("Target Class Distribution")
plt.show()

# Average message length
df["text_length"] = df[text_col].apply(lambda x: len(str(x)))
sns.histplot(df["text_length"], bins=50)
plt.title("Distribution of Message Length")
plt.show()

# ==========================
# STEP 3: MODEL TRAINING
# ==========================
X = df[text_col]
y = df[target_col]

# Encode target if it's text (spam/ham)
if y.dtype == 'object':
    le = LabelEncoder()
    y = le.fit_transform(y)
    os.makedirs("output", exist_ok=True)
    joblib.dump(le, "output/label_encoder.pkl")

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_tfidf = tfidf.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)

# Model: Logistic Regression
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model and vectorizer
os.makedirs("output", exist_ok=True)
joblib.dump(model, "output/spam_classifier.pkl")
joblib.dump(tfidf, "output/tfidf_vectorizer.pkl")

print("\n✅ Model and vectorizer saved successfully in 'output/' folder.")
