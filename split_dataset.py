import pandas as pd
from sklearn.model_selection import train_test_split

# ---- INPUT FILE ----
INPUT_FILE = r"C:\Users\Pradhumn\OneDrive\Desktop\Pradhumn- DS\New Project\data\IMDB Dataset.csv"

def split_data():
    print("\nReading dataset...")
    df = pd.read_csv(INPUT_FILE)

    print("Columns found:", df.columns.tolist())

    # Rename IMDB default columns
    if "review" in df.columns and "sentiment" in df.columns:
        print("Renaming columns: review → text, sentiment → label")
        df = df.rename(columns={"review": "text", "sentiment": "label"})

    # Convert sentiment to numeric
    if df["label"].dtype == object:
        print("Converting sentiment labels to numeric (positive=1, negative=0)")
        df["label"] = df["label"].map({"positive": 1, "negative": 0})

    print("\nSplitting into train and test...")

    train_df, test_df = train_test_split(
        df,
        test_size=0.15,
        random_state=42,
        stratify=df["label"]
    )

    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    print("\nSaved:")
    print("   • data/train.csv")
    print("   • data/test.csv")

if __name__ == "__main__":
    split_data()
