"""
preprocess_stock_data():
Adds time_idx and maps tickers to numeric IDs (stock_id) — useful for time series modeling.

add_direction_target():
Creates a binary target (up/down) based on whether next day's close is higher.

merge_stock_and_sentiment():
Merges a stock CSV and sentiment CSV on the Date column, filling missing sentiment values with 0.

full_preprocess():
Combines all preprocessing steps into one pipeline — likely intended for classification tasks.
###predicting direction (↑/↓) — this is a good utility script.
"""

import pandas as pd

def preprocess_stock_data(df):
    # Ensure Date is datetime
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['Ticker', 'Date'])

    # Create time_idx (like time steps)
    df['time_idx'] = df.groupby('Ticker').cumcount()

    # Optional: Create numeric ticker_id
    stock_ids = {ticker: idx for idx, ticker in enumerate(df['Ticker'].unique())}
    df['stock_id'] = df['Ticker'].map(stock_ids)

    return df


def add_direction_target(df):
    # Calculate next day's close
    df['Close_next'] = df.groupby('Ticker')['Close'].shift(-1)
    df['target'] = (df['Close_next'] > df['Close']).astype(int)

    # Drop the helper column
    df.drop(columns=['Close_next'], inplace=True)

    return df


def full_preprocess(df):
    df = preprocess_stock_data(df)
    df = add_direction_target(df)
    df.dropna(inplace=True)  # Drop last row where shift created NaN
    return df



def merge_stock_and_sentiment(stock_filepath, sentiment_filepath):
    # Load stock data
    stock_df = pd.read_csv(stock_filepath)
    stock_df.columns = stock_df.columns.str.strip().str.capitalize()
    stock_df["Date"] = pd.to_datetime(stock_df["Date"])

    # Load sentiment data
    sentiment_df = pd.read_csv(sentiment_filepath)
    sentiment_df["Date"] = pd.to_datetime(sentiment_df["Date"])

    # Merge on Date
    merged = pd.merge(stock_df, sentiment_df, on="Date", how="left")

    # Optionally: fill missing sentiment with 0
    merged[["positive", "neutral", "negative"]] = merged[["positive", "neutral", "negative"]].fillna(0)

    return merged

