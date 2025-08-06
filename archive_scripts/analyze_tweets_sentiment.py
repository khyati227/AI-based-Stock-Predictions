"""
Analyzes tweet sentiment using FinBERT for each stock from JSON files (*_tweets.json) inside the tweets/ folder.
Calculates daily average sentiment per stock and saves it as archive/daily_sentiment.csv."""

import os
import json
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification
import torch
from torch.nn.functional import softmax
from tqdm import tqdm

# Load FinBERT
tokenizer = BertTokenizer.from_pretrained("yiyanghkust/finbert-tone")
model = BertForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone")

def classify_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = softmax(logits, dim=1)[0]
    return {"positive": probs[0].item(), "neutral": probs[1].item(), "negative": probs[2].item()}

# Folder with scraped tweet JSONs
tweet_dir = "tweets"
all_sentiment = []

for filename in os.listdir(tweet_dir):
    if filename.endswith("_tweets.json"):
        ticker = filename.split("_")[0].upper()
        print(f"🔍 Processing {ticker}...")

        with open(os.path.join(tweet_dir, filename), "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in tqdm(lines, desc=f"{ticker} tweets"):
            tweet = json.loads(line)
            content = tweet.get("content", "")
            date = tweet.get("date", "")[:10]  # Extract YYYY-MM-DD

            sentiment = classify_sentiment(content)
            sentiment.update({"date": date, "ticker": ticker})
            all_sentiment.append(sentiment)

# Convert to DataFrame
df = pd.DataFrame(all_sentiment)
df["date"] = pd.to_datetime(df["date"])

# Group by date and ticker to get daily average sentiment
daily_sentiment = df.groupby(["date", "ticker"]).mean().reset_index()
daily_sentiment.to_csv("archive/daily_sentiment.csv", index=False)

print("Sentiment saved to archive/daily_sentiment.csv")
