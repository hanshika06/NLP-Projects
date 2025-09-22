
#!/usr/bin/env python3
"""prepare_datasets.py
Downloads the SMS Spam Collection (UCI) and Sentiment Labelled Sentences (UCI),
samples a small subset for quick experiments, and writes CSVs into project folders.
Run: python prepare_datasets.py
"""
import os
import requests
import zipfile
import io
import pandas as pd
import random

BASE_DIR = os.path.dirname(__file__)
SPAM_OUT = os.path.join(BASE_DIR, 'Spam_Email_Classifier', 'spam_data_full.csv')
REVIEWS_OUT = os.path.join(BASE_DIR, 'Product_Review_Rating_Predictor', 'reviews_data_full.csv')

def download_and_extract(url, inner_filename=None):
    print(f'Downloading: {url}')
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    if inner_filename:
        with z.open(inner_filename) as f:
            return f.read().decode('utf-8', errors='replace')
    else:
        # If only one file inside, return its contents
        names = z.namelist()
        for name in names:
            if not name.endswith('/'):
                with z.open(name) as f:
                    return f.read().decode('utf-8', errors='replace')
    raise FileNotFoundError('Could not locate file inside zip')

def prepare_spam_sample():
    # UCI SMS Spam Collection ZIP
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip'
    txt = download_and_extract(url, inner_filename='SMSSpamCollection')
    lines = [l for l in txt.splitlines() if l.strip()]
    data = [line.split('\t',1) for line in lines if '\t' in line]
    df = pd.DataFrame(data, columns=['label','message'])
    df.to_csv(SPAM_OUT, index=False)
    # sample small subset for quick experiments
    sample = pd.concat([df[df['label']=='spam'].sample(n=200, random_state=42),
                        df[df['label']=='ham'].sample(n=800, random_state=42)]).sample(frac=1, random_state=42)
    sample.to_csv(os.path.join(BASE_DIR, 'Spam_Email_Classifier', 'spam_data.csv'), index=False)
    print('Saved spam full and sample CSVs.')

def prepare_reviews_sample():
    # UCI Sentiment Labelled Sentences ZIP
    url = 'http://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip'
    txt = download_and_extract(url)  # will pick first file if inner_filename omitted
    # However UCI zip contains multiple files; instead download and unzip locally
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = z.namelist()
    frames = []
    for name in names:
        if name.endswith('.txt'):
            with z.open(name) as f:
                content = f.read().decode('utf-8', errors='replace')
                rows = [line.rsplit('\t',1) for line in content.splitlines() if '\t' in line]
                df = pd.DataFrame(rows, columns=['review','label'])
                frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    # Map label (1 positive, 0 negative) to sentiment strings
    all_df['sentiment'] = all_df['label'].map({'1':'Positive','0':'Negative',1:'Positive',0:'Negative'})
    all_df = all_df[['review','sentiment']]
    all_df.to_csv(REVIEWS_OUT, index=False)
    # create a small 1000-sample CSV (balanced)
    pos = all_df[all_df['sentiment']=='Positive'].sample(n=500, random_state=42)
    neg = all_df[all_df['sentiment']=='Negative'].sample(n=500, random_state=42)
    sample = pd.concat([pos, neg]).sample(frac=1, random_state=42)
    sample.to_csv(os.path.join(BASE_DIR, 'Product_Review_Rating_Predictor', 'reviews_data.csv'), index=False)
    print('Saved reviews full and sample CSVs.')

if __name__ == '__main__':
    prepare_spam_sample()
    prepare_reviews_sample()
    print('Done. Datasets are in the project folders.')
