from gnews import GNews
import pandas as pd

gn = GNews(language='en', country='US', period='1d', max_results=100)
articles = gn.get_news('Amazon')

data=[]
for article in articles:
    print("Title:", article['title'])
    print("Date:", article['published date'])
    print("Source:", article['publisher']['title'])
    print("Description:", article['description'])
    print("URL:", article['url'])
    print("-" * 80)

df = pd.DataFrame(data)

# Save to CSV
df.to_csv('amazon_news.csv', index=False)

print(f"✅ Saved {len(df)} articles to 'amazon_news.csv'")