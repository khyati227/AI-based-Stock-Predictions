import feedparser
import pandas as pd
from newsapi.newsapi_client import NewsApiClient
import os

def fetch_news(query="Google", rss_stock_term="Google", output_file="google_news_combined.csv"):
    print(f"\nFetching news for: {query}")


    rss_url = f"https://news.google.com/rss/search?q={rss_stock_term}&hl=en-US&gl=US&ceid=US:en"
    rss_feed = feedparser.parse(rss_url)

    rss_data = []
    for entry in rss_feed.entries:
        rss_data.append({
            'title': entry.title,
            'published': entry.published,
            'link': entry.link,
            'source': entry.source.title if 'source' in entry else 'Google News RSS',
            'summary': entry.summary if 'summary' in entry else ''
        })
    rss_df = pd.DataFrame(rss_data)


    print("Fetching from NewsAPI...")
    newsapi = NewsApiClient(api_key="cdbb1233f07b4327b1e5a9432fcf88e1")

    try:
        response = newsapi.get_everything(q=query, language='en', sort_by='publishedAt', page_size=100)
        newsapi_data = []
        for article in response['articles']:
            newsapi_data.append({
                'title': article['title'],
                'published': article['publishedAt'],
                'link': article['url'],
                'source': article['source']['name'],
                'summary': article['description']
            })
        newsapi_df = pd.DataFrame(newsapi_data)
    except Exception as e:
        print("Error fetching from NewsAPI:", e)
        newsapi_df = pd.DataFrame()

    # Combine+Save
    combined_df = pd.concat([rss_df, newsapi_df], ignore_index=True)

    if os.path.exists(output_file):
        existing = pd.read_csv(output_file)
        combined_df = pd.concat([existing, combined_df], ignore_index=True)

    combined_df.drop_duplicates(subset=['title', 'link'], inplace=True)
    combined_df.to_csv(output_file, index=False)

    print(f"News saved to '{output_file}' with {len(combined_df)} total entries.")
