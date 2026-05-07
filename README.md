# EEG Emotion Classification + Prediction Web App

This Streamlit app converts the EEG emotion Colab workflow into a user-style website.

## Features

- Upload full EEG training CSV
- Select target column, usually `label`
- Train machine learning models:
  - Random Forest
  - XGBoost
  - SVM
  - Logistic Regression
  - KNN
- Optionally train deep learning models:
  - MLP
  - CNN
  - CNN-LSTM-Attention
- View:
  - Accuracy table
  - Best model
  - Classification reports
  - Confusion matrices
  - Accuracy graph
- Upload a one-row CSV and predict:
  - POSITIVE
  - NEUTRAL
  - NEGATIVE

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Prediction CSV format

After training, upload a CSV containing one row or multiple rows with the same feature columns as the training CSV.

The target column, such as `label`, is optional. If present, the app ignores it while predicting.

## Free deployment

You can deploy this on:

- Hugging Face Spaces using Streamlit SDK
- Streamlit Community Cloud

For deep learning models, Hugging Face Spaces is usually better because it gives more free RAM.
