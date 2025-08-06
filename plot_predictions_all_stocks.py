import pandas as pd
import matplotlib.pyplot as plt

# === List of stocks and their saved prediction files ===
stocks = {
    "AAPL": "aapl_tft_predictions.csv",
    "MSFT": "msft_tft_predictions.csv",
    "AMZN": "amzn_tft_predictions.csv",
    "GOOGL": "googl_tft_predictions.csv"
}

plt.figure(figsize=(14, 8))

for stock, file in stocks.items():
    df = pd.read_csv(file)
    df["date"] = pd.to_datetime(df["date"])

    plt.plot(df["date"], df["actual"], label=f"{stock} Actual", linestyle="solid")
    plt.plot(df["date"], df["predicted"], label=f"{stock} Predicted", linestyle="dashed")

# === Chart Formatting ===
plt.title("📊 Actual vs Predicted Closing Prices for All Stocks")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.grid(True)
plt.legend()
plt.tight_layout()

# === Save or show plot ===
plt.savefig("actual_vs_predicted_all_stocks.png", dpi=300)
plt.show()
