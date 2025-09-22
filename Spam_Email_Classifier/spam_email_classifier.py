# Spam Email Classifier

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('spam_data.csv')

# Preprocess text
X = data['message']
y = data['label']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
X_vec = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.3, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ROC Curve for spam class
from sklearn.preprocessing import label_binarize
import numpy as np
y_bin = label_binarize(y_test, classes=['ham','spam'])
y_score = model.predict_proba(X_test)[:,1]
fpr, tpr, thresholds = roc_curve(y_bin, y_score)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label='AUC = %0.2f' % roc_auc)
plt.plot([0,1],[0,1],'--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()
