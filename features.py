import pandas as pd
import numpy as np
import os

FOLDER = "stockdata"
OUTPUT_FOLDER = "stockfeatures"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def generate_features_for(symbol):
    input_path = os.path.join(FOLDER, f"{symbol}.csv")
    output_path = os.path.join(OUTPUT_FOLDER, f"{symbol}_features.csv")

    if not os.path.exists(input_path):
        print(f"Missing data for {symbol}")
        return

    df = pd.read_csv(input_path, index_col=0, parse_dates=True)
    df = df[df.index >= '2022-01-01']
    df.dropna(inplace=True)

    # Base Features
    df['daily_return'] = df['close'].pct_change()
    df['ma_10'] = df['close'].rolling(10).mean()
    df['ma_50'] = df['close'].rolling(50).mean()
    df['ma_200'] = df['close'].rolling(200).mean()
    df['volatility_10'] = df['close'].rolling(10).std()
    df['momentum'] = df['close'] - df['close'].shift(10)
    df['p_ma_ratio'] = df['close'] / df['ma_10']
    df['price_to_ma_200'] = df['close'] / df['ma_200']
    df['volume_change_pct'] = df['volume'].pct_change()

    # Bollinger Bands
    df['bb_upper'] = df['ma_10'] + 2 * df['volatility_10']
    df['bb_lower'] = df['ma_10'] - 2 * df['volatility_10']
    df['bollinger_band_width'] = df['bb_upper'] - df['bb_lower']

    #RSI (14)
    df['rsi_14'] = compute_rsi(df['close'], period=14)

    # MACD
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_diff'] = df['macd'] - df['macd_signal']

    df.dropna(inplace=True)
    df.to_csv(output_path)
    print(f"Features generated for {symbol}: {output_path}")

def generate_features():
    top_stocks = ["AAPL", "MSFT", "GOOGL", "AMZN"]
    for symbol in top_stocks:
        generate_features_for(symbol)
