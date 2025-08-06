import pandas as pd
import os

def merge_sentiment():
    FEATURES_FOLDER = "stockfeatures"
    SENTIMENT_FILE = "daily_sentiment.csv"

    # Load sentiment data
    sent_df = pd.read_csv(SENTIMENT_FILE, parse_dates=["date"])


    files = [
        f for f in os.listdir(FEATURES_FOLDER)
        if f.endswith("_features.csv") and "_merged" not in f
    ]

    for file in files:
        symbol = file.replace("_features.csv", "")
        input_path = os.path.join(FEATURES_FOLDER, file)
        output_path = os.path.join(FEATURES_FOLDER, f"{symbol}_merged_features.csv")

        # Load stock features
        df = pd.read_csv(input_path, parse_dates=["date"])

        # Merge with sentiment
        merged = pd.merge(df, sent_df, on="date", how="left")

        print(f"Checking sentiment column for: {symbol}")


        if "avg_sentiment" in merged.columns:
            merged["avg_sentiment"] = merged["avg_sentiment"].fillna(0)
        else:
            merged["avg_sentiment"] = 0  # Assign default 0 if column missing entirely

        # Save merged result
        merged.to_csv(output_path, index=False)
        print(f"Merged sentiment into: {output_path}")
