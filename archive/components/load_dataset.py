import pandas as pd

def load_dataset(file_path):
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully!")
    return df
