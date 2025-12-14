import pandas as pd
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text):
    """
    Clean and preprocess job text
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)   # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)         # remove special characters
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return " ".join(words)


def load_and_preprocess_data(csv_path):
    """
    Load dataset and prepare text + labels
    """
    df = pd.read_csv(csv_path)

    # Use only required columns
    df = df[['title', 'description', 'fraudulent']]

    # Remove missing values
    df.dropna(inplace=True)

    # Combine title + description
    df['text'] = df['title'] + " " + df['description']

    # Clean text
    df['text'] = df['text'].apply(clean_text)

    X = df['text']          # input text
    y = df['fraudulent']    # target labels (0 = Real, 1 = Fake)

    return X, y
