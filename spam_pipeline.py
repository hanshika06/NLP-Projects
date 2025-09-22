
#!/usr/bin/env python3
"""spam_pipeline.py
Loads Spam CSV, preprocesses, trains NB and LogisticRegression, saves models and figures.
Run: python spam_pipeline.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, classification_report
import joblib

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, 'Spam_Email_Classifier', 'spam_data.csv')
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError('spam_data.csv not found. Run prepare_datasets.py first.')

df = pd.read_csv(DATA_PATH)
df['message'] = df['message'].astype(str)
X = df['message']
y = (df['label']=='spam').astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

tfidf = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

nb = MultinomialNB(alpha=1.0)
nb.fit(X_train_tfidf, y_train)
y_pred_nb = nb.predict(X_test_tfidf)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tfidf, y_train)
y_prob = lr.predict_proba(X_test_tfidf)[:,1]
y_pred_lr = lr.predict(X_test_tfidf)

# Save models and vectorizer
out_dir = os.path.join(BASE_DIR, 'Spam_Email_Classifier', 'outputs')
os.makedirs(out_dir, exist_ok=True)
joblib.dump(nb, os.path.join(out_dir, 'nb_model.joblib'))
joblib.dump(lr, os.path.join(out_dir, 'lr_model.joblib'))
joblib.dump(tfidf, os.path.join(out_dir, 'tfidf_vectorizer.joblib'))

# Confusion matrix (LR)
cm = confusion_matrix(y_test, y_pred_lr)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['ham','spam'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix - Logistic Regression')
plt.savefig(os.path.join(out_dir, 'confusion_matrix_spam.png'), bbox_inches='tight')
plt.close()

# ROC Curve (LR)
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, lw=2)
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'ROC Curve (AUC = {roc_auc:.4f})')
plt.savefig(os.path.join(out_dir, 'roc_spam.png'), bbox_inches='tight')
plt.close()

print('Spam pipeline complete. Outputs saved in:', out_dir)
print('\nClassification report (Logistic Regression):')
print(classification_report(y_test, y_pred_lr, digits=4))
