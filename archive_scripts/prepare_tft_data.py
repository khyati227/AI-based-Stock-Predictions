# # tft/prepare_tft_data.py
#
# import pandas as pd
# from pytorch_forecasting import TimeSeriesDataSet
# from pytorch_forecasting.data import NaNLabelEncoder
# from sklearn.preprocessing import StandardScaler
#
# def prepare_dataset(file_path, symbol, prediction_length=1, context_length=60):
#     df = pd.read_csv(file_path, parse_dates=["date"])
#
#     # Add required TFT fields
#     df["symbol"] = symbol
#     df["time_idx"] = (df["date"] - df["date"].min()).dt.days
#
#     # Target column: predict next day's closing price (can change to classification later)
#     df["target"] = df["close"].shift(-1)
#     df = df.dropna()
#
#     # Normalize continuous columns
#     continuous_cols = [col for col in df.columns if col not in ['date', 'symbol', 'time_idx', 'target']]
#     scaler = StandardScaler()
#     df[continuous_cols] = scaler.fit_transform(df[continuous_cols])
#
#     dataset = TimeSeriesDataSet(
#         df,
#         time_idx="time_idx",
#         target="target",
#         group_ids=["symbol"],
#         max_encoder_length=context_length,
#         max_prediction_length=prediction_length,
#         time_varying_known_reals=["time_idx"],
#         time_varying_unknown_reals=continuous_cols + ["target"],
#         target_normalizer=NaNLabelEncoder()
#     )
#
#     return dataset, df

# tft/prepare_tft_data.py

import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import NaNLabelEncoder
from sklearn.preprocessing import StandardScaler

def prepare_dataset(file_path, symbol, prediction_length=1, context_length=30):
    print(f"📄 Loading file: {file_path}")
    df = pd.read_csv(file_path, parse_dates=["date"])

    print(f"🧼 Cleaning and preparing data...")
    df["symbol"] = symbol
    df["time_idx"] = (df["date"] - df["date"].min()).dt.days

    # Create target column (next day's close)
    df["target"] = df["close"].shift(-1)

    # Drop rows with missing values after shift
    df = df.dropna()
    print(f"✅ {len(df)} rows remaining after cleaning.")

    # Show final few rows for sanity check
    print(df[["date", "close", "target"]].tail(5))

    # Normalize continuous features (excluding IDs, dates, and target)
    exclude_cols = ['date', 'symbol', 'time_idx', 'target']
    continuous_cols = [col for col in df.columns if col not in exclude_cols]

    print(f"🔢 Normalizing features: {continuous_cols}")
    scaler = StandardScaler()
    df[continuous_cols] = scaler.fit_transform(df[continuous_cols])

    dataset = TimeSeriesDataSet(
        df,
        time_idx="time_idx",
        target="target",
        group_ids=["symbol"],
        max_encoder_length=context_length,
        max_prediction_length=prediction_length,
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=continuous_cols + ["target"],
        target_normalizer=NaNLabelEncoder(),
        allow_missing_timesteps=True  # 🔥 add this line
    )

    print(f"📦 TimeSeriesDataset contains {len(dataset)} samples.")
    return dataset, df
