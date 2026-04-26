import pandas as pd
import os

def prepare_data():
    os.makedirs("data/processed", exist_ok=True)
    url = "https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv"
    df = pd.read_csv(url)
    df.dropna(inplace=True)
    df.to_csv("data/processed/titanic_clean.csv", index=False)
    print("Data prepared")

if __name__ == "__main__":
    prepare_data()
