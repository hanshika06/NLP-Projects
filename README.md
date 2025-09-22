# Project S3 

This repository contains two projects: Spam Email Classifier and Product Review Rating Predictor.

## What I added
- `prepare_datasets.py` — downloads SMS Spam Collection and Sentiment Labelled Sentences from UCI, creates small sampled CSVs for quick experiments.
  - SMS Spam Collection (UCI): https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection. 
  - Sentiment Labelled Sentences (UCI): https://archive.ics.uci.edu/datasets/Sentiment+Labelled+Sentences. 
- `spam_pipeline.py` — runs preprocessing, TF-IDF, MultinomialNB & LogisticRegression, saves models and figures.
- `reviews_pipeline.py` — runs preprocessing, TF-IDF, LogisticRegression (binary sentiment), saves models and figures.
- `run_all.py` — runs the full pipeline end-to-end (prepare -> spam -> reviews).
- `requirements.txt` — all required Python packages.

## How to run 
1. Clone/unzip the repo.
2. Create a virtual env and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
3. Run everything:
   ```bash
   python run_all.py
   ```
   This will download the datasets (from UCI), create sampled CSVs, train models, and save outputs (figures and models).

## Notes
- If UCI links fail or you prefer Kaggle versions (e.g., Amazon Fine Food Reviews), download them manually from Kaggle and place the CSVs into the corresponding folders.
- The `prepare_datasets.py` downloads full datasets then creates a balanced small sample for quick experiments. 


