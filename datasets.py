import requests
import pandas as pd
import os
import time
from datetime import datetime, timedelta

API_KEY = 'NHKXR2RLK6B8337E'
STOCKS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
FOLDER = "stockdata"
os.makedirs(FOLDER, exist_ok=True)

def fetch_data(symbol):
    print(f"\nFetching full data for {symbol}...")
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "outputsize": "full",
        "apikey": API_KEY
    }

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        json_data = response.json()

        if "Time Series (Daily)" not in json_data:
            print(f"Failed to fetch {symbol}: {json_data.get('Note', 'No data returned.')}")
            return None

        df = pd.DataFrame.from_dict(json_data["Time Series (Daily)"], orient="index", dtype=float)
        df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)
        df.columns = [col.split(". ")[1] for col in list(json_data["Time Series (Daily)"].values())[0].keys()]

        cutoff_date = datetime.now() - timedelta(days=5*365)
        df = df[df.index >= cutoff_date]

        return df

    except Exception as e:
        print(f"Error fetching {symbol}: {e}")
        return None

def update_csv(symbol):
    filepath = os.path.join(FOLDER, f"{symbol}.csv")
    new_data = fetch_data(symbol)
    if new_data is None:
        return

    if os.path.exists(filepath):
        existing = pd.read_csv(filepath, index_col=0, parse_dates=True)
        combined = pd.concat([existing, new_data])
        combined = combined[~combined.index.duplicated(keep='last')].sort_index()
        print(f"{symbol}: Merged {len(new_data)} new rows.")
    else:
        combined = new_data
        print(f"{symbol}: CSV created.")

    cutoff_date = datetime.now() - timedelta(days=5*365)
    combined = combined[combined.index >= cutoff_date]

    combined.to_csv(filepath, index_label='date')
    print(f"Saved {symbol} to {filepath}")

def download_data():
    print("\nDownloading latest data for all stocks...")
    for stock in STOCKS:
        update_csv(stock)
        time.sleep(15)  # Respect Alpha Vantage API limits
    print("\nAll stocks processed successfully.")
