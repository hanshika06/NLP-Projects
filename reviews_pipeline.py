
#!/usr/bin/env python3
"""reviews_pipeline.py
Loads reviews CSV, preprocesses, trains LogisticRegression (binary Positive/Negative), saves figures.
Run: python reviews_pipeline.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, 'Product_Review_Rating_Predictor', 'reviews_data.csv')
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError('reviews_data.csv not found. Run prepare_datasets.py first.')

df = pd.read_csv(DATA_PATH)
df['review'] = df['review'].astype(str)
X = df['review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

tfidf = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

lr = LogisticRegression(max_iter=1000, multi_class='ovr')
lr.fit(X_train_tfidf, y_train)
y_pred = lr.predict(X_test_tfidf)

out_dir = os.path.join(BASE_DIR, 'Product_Review_Rating_Predictor', 'outputs')
os.makedirs(out_dir, exist_ok=True)
joblib.dump(lr, os.path.join(out_dir, 'lr_model.joblib'))
joblib.dump(tfidf, os.path.join(out_dir, 'tfidf_vectorizer.joblib'))

print('Classification report:')
print(classification_report(y_test, y_pred, digits=4))

# Class-wise accuracy bar chart
labels = sorted(df['sentiment'].unique())
accs = []
for lab in labels:
    idx = (y_test==lab)
    if idx.sum()>0:
        accs.append(accuracy_score(y_test[idx], y_pred[idx]))
    else:
        accs.append(0.0)

plt.figure(figsize=(6,4))
plt.bar(labels, accs)
plt.xlabel('Class')
plt.ylabel('Accuracy')
plt.title('Class-wise Accuracy')
plt.ylim(0,1)
plt.savefig(os.path.join(out_dir, 'class_accuracy_reviews.png'), bbox_inches='tight')
plt.close()

print('Reviews pipeline complete. Outputs saved in:', out_dir)
