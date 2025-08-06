import pandas as pd
import os
import torch
import numpy as np
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import GroupNormalizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_predictions():
    #
    base_dir = os.path.dirname(os.path.abspath(__file__))
    stock_list = ["AAPL", "MSFT", "AMZN", "GOOGL"]
    max_encoder_length = 30
    max_prediction_length = 1

    summary_results = []

    for stock_symbol in stock_list:
        print(f"\nEvaluating {stock_symbol}...")

        #csv_path = os.path.join(base_dir, "stockfeatures", f"{stock_symbol}_merged_features.csv")
        csv_path = os.path.join(base_dir, "..", "stockfeatures", f"{stock_symbol}_merged_features.csv")
        # model_path = os.path.join(base_dir, "models", "tft_stock_model.ckpt")
        model_path = os.path.join(base_dir, "..", "models", "tft_stock_model.ckpt")

        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        df["time_idx"] = range(len(df))
        df["group_id"] = stock_symbol

        # Load model
        tft = TemporalFusionTransformer.load_from_checkpoint(model_path)

        all_predictions, all_actuals, all_dates = [], [], []

        for i in range(len(df) - max_encoder_length - max_prediction_length):
            encoder_start = i
            encoder_end = i + max_encoder_length
            decoder_end = encoder_end + max_prediction_length

            predict_df = df.iloc[encoder_start:decoder_end].copy()
            if len(predict_df) < max_encoder_length + max_prediction_length:
                continue

            dataset = TimeSeriesDataSet(
                predict_df,
                time_idx="time_idx",
                target="close",
                group_ids=["group_id"],
                max_encoder_length=max_encoder_length,
                max_prediction_length=max_prediction_length,
                time_varying_known_reals=["time_idx"],
                time_varying_unknown_reals=[
                    "open", "high", "low", "close", "volume", "daily_return",
                    "ma_10", "ma_50", "ma_200", "volatility_10", "momentum",
                    "p_ma_ratio", "price_to_ma_200", "volume_change_pct",
                    "bb_upper", "bb_lower", "bollinger_band_width",
                    "rsi_14", "macd", "macd_signal", "macd_diff", "avg_sentiment"
                ],
                static_categoricals=["group_id"],
                target_normalizer=GroupNormalizer(groups=["group_id"]),
            )

            dataloader = dataset.to_dataloader(train=False, batch_size=1)
            predictions = tft.predict(dataloader)
            predicted_price = predictions[0][0].item()
            actual_price = predict_df.iloc[-1]["close"]
            prediction_date = predict_df.iloc[-1]["date"]

            all_predictions.append(predicted_price)
            all_actuals.append(actual_price)
            all_dates.append(prediction_date)

        # Evaluate
        mae = mean_absolute_error(all_actuals, all_predictions)
        mse = mean_squared_error(all_actuals, all_predictions)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((np.array(all_actuals) - np.array(all_predictions)) / np.array(all_actuals))) * 100
        r2 = r2_score(all_actuals, all_predictions)

        print(f"{stock_symbol} Metrics:")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"R²:   {r2:.4f}")

        # Save results
        results_df = pd.DataFrame({
            "date": all_dates,
            "actual": all_actuals,
            "predicted": all_predictions,
            "abs_error": np.abs(np.array(all_actuals) - np.array(all_predictions)),
            "percent_error": np.abs((np.array(all_actuals) - np.array(all_predictions)) / np.array(all_actuals)) * 100
        })
        results_df.to_csv(f"{stock_symbol.lower()}_tft_predictions.csv", index=False)

        # predict next day
        next_df = df.iloc[-max_encoder_length:].copy()
        next_time_idx = df["time_idx"].max() + 1
        next_row = next_df.iloc[-1:].copy()
        next_row["time_idx"] = next_time_idx
        next_df = pd.concat([next_df, next_row], ignore_index=True)
        next_df["group_id"] = stock_symbol

        next_dataset = TimeSeriesDataSet(
            next_df,
            time_idx="time_idx",
            target="close",
            group_ids=["group_id"],
            max_encoder_length=max_encoder_length,
            max_prediction_length=max_prediction_length,
            time_varying_known_reals=["time_idx"],
            time_varying_unknown_reals=[
                "open", "high", "low", "close", "volume", "daily_return",
                "ma_10", "ma_50", "ma_200", "volatility_10", "momentum",
                "p_ma_ratio", "price_to_ma_200", "volume_change_pct",
                "bb_upper", "bb_lower", "bollinger_band_width",
                "rsi_14", "macd", "macd_signal", "macd_diff", "avg_sentiment"
            ],
            static_categoricals=["group_id"],
            target_normalizer=GroupNormalizer(groups=["group_id"]),
        )

        next_loader = next_dataset.to_dataloader(train=False, batch_size=1)
        next_prediction = tft.predict(next_loader)[0][0].item()
        print(f"Predicted next-day closing price: ${next_prediction:.2f}")

        summary_results.append({
            "Stock": stock_symbol,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE (%)": mape,
            "R²": r2,
            "Next Predicted Close": next_prediction
        })


    summary_df = pd.DataFrame(summary_results)
    summary_df.to_csv("tft_model_summary.csv", index=False)
    print("\nSaved overall summary to tft_model_summary.csv")
