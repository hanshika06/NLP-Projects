# Product Review Rating Predictor

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('reviews_data.csv')

# Preprocess text
X = data['review']
y = data['sentiment']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
X_vec = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.3, random_state=42)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))

# Class-wise accuracy bar chart
import numpy as np
from sklearn.metrics import accuracy_score

classes = y.unique()
accs = []
for cls in classes:
    idx = y_test==cls
    accs.append(accuracy_score(y_test[idx], y_pred[idx]))

plt.bar(classes, accs)
plt.xlabel('Class')
plt.ylabel('Accuracy')
plt.title('Class-wise Accuracy')
plt.show()
