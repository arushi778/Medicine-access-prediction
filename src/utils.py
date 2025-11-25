# utils.py
import pandas as pd
import os

def load_data(path, target_column):
    """
    Load preprocessed CSV and split features and target.
    Returns X (features) and y (target)
    """
    df = pd.read_csv(path)
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y

def create_folder(path):
    """Create folder if it doesn't exist"""
    if not os.path.exists(path):
        os.makedirs(path)
