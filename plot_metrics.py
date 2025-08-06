import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_summary_metrics():
    summary_path = "tft_model_summary.csv"

    if not os.path.exists(summary_path):
        print("❌ tft_model_summary.csv not found. Please run predictions first.")
        return

    df = pd.read_csv(summary_path)

    stocks = df["Stock"]
    mae = df["MAE"]
    rmse = df["RMSE"]
    mape = df["MAPE (%)"]
    r2 = df["R²"]

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("TFT Model Performance Comparison Across Stocks", fontsize=16)

    axs[0].bar(stocks, mae)
    axs[0].set_title("MAE (Mean Absolute Error)")
    axs[0].set_ylabel("Error ($)")
    axs[0].grid(True, axis='y')

    axs[1].bar(stocks, rmse)
    axs[1].set_title("RMSE (Root Mean Squared Error)")
    axs[1].set_ylabel("Error ($)")
    axs[1].grid(True, axis='y')

    axs[2].bar(stocks, mape)
    axs[2].set_title("MAPE (%)")
    axs[2].set_ylabel("Percent Error")
    axs[2].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig("tft_stock_metrics_bar_chart.png")
    plt.show()

    print("Performance chart saved as tft_stock_metrics_bar_chart.png")
