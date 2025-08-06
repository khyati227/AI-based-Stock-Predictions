import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os

# Load prediction summary
summary_path = "tft/tft_model_summary.csv"
predictions_df = pd.read_csv(summary_path) if os.path.exists(summary_path) else pd.DataFrame()

# Load technical indicator data
def load_stock_data(symbol):
    path = f"stockfeatures/{symbol}_merged_features.csv"
    return pd.read_csv(path, parse_dates=["date"])

# explanations
indicator_explanations = {
    "rsi_14": "RSI (0–100): Over 70 = overbought. Under 30 = oversold.",
    "macd": "MACD: Positive = upward momentum, negative = downward.",
    "macd_signal": "MACD Signal: Used to spot buy/sell crossovers.",
    "macd_diff": "MACD Diff: Strength of divergence between MACD & Signal.",
    "ma_10": "10-Day MA: Short-term trend.",
    "ma_50": "50-Day MA: Medium-term trend.",
    "ma_200": "200-Day MA: Long-term trend signal.",
    "volatility_10": "Volatility: Measures short-term price variability.",
    "momentum": "Momentum: Speed of price movement.",
    "p_ma_ratio": "Price/MA Ratio: How far price is from MA.",
    "price_to_ma_200": "Price vs MA 200: Spot if above/below long-term trend.",
    "bb_upper": "Bollinger Upper Band: Price above may mean overbought.",
    "bb_lower": "Bollinger Lower Band: Below = potentially oversold.",
    "bollinger_band_width": "Band Width: Wider = more volatile.",
    "volume_change_pct": "Volume Change %: Trading activity spike/drop.",
    "avg_sentiment": "Sentiment (−1 to 1): 1 = great news, −1 = bad news."
}


st.sidebar.title("📈 Stock Comparison")
stocks = ["AAPL", "MSFT", "GOOGL", "AMZN"]
stock1 = st.sidebar.selectbox("Primary Stock", stocks, index=0)
stock2 = st.sidebar.selectbox("Compare With (optional)", ["None"] + stocks, index=0)


st.sidebar.markdown("### 📅Select Date Range")
default_df = load_stock_data(stock1)
min_date = default_df["date"].min()
max_date = default_df["date"].max()
start_date, end_date = st.sidebar.date_input("Date range", [min_date, max_date], min_value=min_date, max_value=max_date)


def filter_by_date(df, start_date, end_date):
    return df[(df["date"] >= pd.to_datetime(start_date)) & (df["date"] <= pd.to_datetime(end_date))]

df1 = filter_by_date(load_stock_data(stock1), start_date, end_date)
df2 = filter_by_date(load_stock_data(stock2), start_date, end_date) if stock2 != "None" else None

# Main page
st.title("📊 Stock Dashboard")
st.markdown("Hover on the chart to see daily prices.")

# --- Line Graph ---
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df1["date"], y=df1["close"],
    mode='lines+markers',
    name=stock1,
    hovertemplate='Date: %{x}<br>Price: $%{y:.2f}<extra></extra>',
    hoverlabel=dict(bgcolor="yellow", font=dict(color="red"))
))

if df2 is not None:
    fig.add_trace(go.Scatter(
        x=df2["date"], y=df2["close"],
        mode='lines+markers',
        name=stock2,
        hovertemplate='Date: %{x}<br>Price: $%{y:.2f}<extra></extra>',
        hoverlabel=dict(bgcolor="yellow", font=dict(color="red"))
    ))

fig.update_layout(title="Daily Closing Prices", xaxis_title="Date", yaxis_title="Price", template="plotly_white")
st.plotly_chart(fig, use_container_width=True)


def get_prediction(symbol):
    if not predictions_df.empty and "Stock" in predictions_df.columns:
        symbol = symbol.strip().upper()
        predictions_df["Stock"] = predictions_df["Stock"].str.strip().str.upper()
        row = predictions_df[predictions_df["Stock"] == symbol]
        if not row.empty and "Next Predicted Close" in row.columns:
            return row["Next Predicted Close"].values[0]
    return None



pred_price1 = get_prediction(stock1)
st.subheader(f"{stock1} Predicted Next-Day Closing Price")
if pred_price1:
    st.markdown(f"**${pred_price1:.2f}**")
else:
    st.markdown("Prediction not found.")

if stock2 != "None":
    pred_price2 = get_prediction(stock2)
    st.subheader(f"{stock2} Predicted Next-Day Closing Price")
    if pred_price2:
        st.markdown(f"**${pred_price2:.2f}**")
    else:
        st.markdown("Prediction not found.")


st.sidebar.markdown("### 📊Technical Indicators")
selected_df = df1 if df1 is not None else default_df
for ind in indicator_explanations:
    if ind in selected_df.columns:
        val = selected_df[ind].iloc[-1]
        st.sidebar.markdown(f"**{ind}**: {val:.2f}")
        st.sidebar.caption(indicator_explanations[ind])

# C:\Users\khyat\AppData\Local\Programs\Python\Python39\python.exe -m streamlit run app.py