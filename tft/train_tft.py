import os
import pandas as pd
from glob import glob
import torch

from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor

from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

if __name__ == '__main__':
    import torch.multiprocessing
    torch.multiprocessing.set_start_method("spawn", force=True)

    # loading data
    data_dir = os.path.join(os.path.dirname(__file__), "../stockfeatures")
    all_files = glob(os.path.join(data_dir, "*_merged_features.csv"))

    print(f"[DEBUG] Found {len(all_files)} files in '{data_dir}'")
    print("Files found:", all_files)

    df_list = []
    for file in all_files:
        symbol = os.path.basename(file).split("_")[0]
        df = pd.read_csv(file, parse_dates=["date"])
        df["symbol"] = symbol
        df = df[df["date"].dt.dayofweek < 5]  # remove weekends
        df_list.append(df)

    for file in all_files:
        symbol = os.path.basename(file).split("_")[0]
        df_temp = pd.read_csv(file, parse_dates=["date"])
        print(f"Loaded {symbol}: {len(df_temp)} rows")

    df = pd.concat(df_list, ignore_index=True)
    df = df.sort_values(["symbol", "date"])
    df["time_idx"] = df.groupby("symbol").cumcount()

    # defining TimeSeriesDataSet
    max_encoder_length = 30
    max_prediction_length = 1
    training_cutoff = df["time_idx"].max() - max_prediction_length

    training = TimeSeriesDataSet(
        df[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="close",
        group_ids=["symbol"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        static_categoricals=["symbol"],
        time_varying_known_reals=[
            "time_idx", "open", "high", "low", "volume",
            "daily_return", "ma_10", "ma_50", "ma_200",
            "volatility_10", "momentum", "p_ma_ratio", "price_to_ma_200",
            "volume_change_pct", "bb_upper", "bb_lower", "bollinger_band_width",
            "rsi_14", "macd", "macd_signal", "macd_diff", "avg_sentiment"
        ],
        time_varying_unknown_reals=["close"],
        target_normalizer=GroupNormalizer(groups=["symbol"], transformation="softplus")
    )


    batch_size = 128

    print("Max time_idx in full df:", df["time_idx"].max())
    print("Training cutoff:", training_cutoff)
    print("Min prediction idx for validation:", training_cutoff + 1)


    df_val_check = df[df["time_idx"] >= training_cutoff + 1]
    print("Rows available for validation:", len(df_val_check))
    print(df_val_check.groupby("symbol").size())

    train_dataloader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    validation = TimeSeriesDataSet.from_dataset(training, df, min_prediction_idx=training_cutoff + 1)
    val_dataloader = validation.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    # defining tft
    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=3e-4,
        hidden_size=16,
        attention_head_size=4,
        dropout=0.1,
        hidden_continuous_size=8,
        output_size=3,
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
        log_interval=-1,
        reduce_on_plateau_patience=4,
    )

    # setting up
    early_stop_callback = EarlyStopping(monitor="val_loss", patience=5, mode="min")
    lr_logger = LearningRateMonitor()

    trainer = Trainer(
        max_epochs=30,
        accelerator="auto",
        callbacks=[early_stop_callback, lr_logger],
        gradient_clip_val=0.1
    )

    # training model
    trainer.fit(tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

    # save
    os.makedirs("models", exist_ok=True)
    trainer.save_checkpoint("models/tft_stock_model.ckpt")
    print("Training complete. Model saved to models/tft_stock_model.ckpt")
