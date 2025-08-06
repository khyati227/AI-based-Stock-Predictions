from datasets import download_data
from features import generate_features
from fetching_news import fetch_news
from merge_sentiment import merge_sentiment
from tft.predict_tft import run_predictions
from plot_metrics import plot_summary_metrics

def main():
    print("Step 1: Downloading latest stock data...")
    download_data()

    print("Step 2: Generating technical indicators...")
    generate_features()

    print("Step 3: Fetching recent news headlines...")
    fetch_news()

    print("Step 4: Merging sentiment with technical features...")
    merge_sentiment()

    print("Step 5: Running TFT model predictions and evaluation...")
    run_predictions()

    print("Step 6: Plotting model performance metrics...")
    plot_summary_metrics()

    print("\nAll steps completed successfully!")

if __name__ == "__main__":
    main()
