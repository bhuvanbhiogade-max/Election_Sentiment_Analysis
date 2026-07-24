import streamlit as st
import pandas as pd
from textblob import TextBlob
import plotly.express as px

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Election Sentiment Analysis",
    page_icon="🗳️",
    layout="wide"
)

st.title("🗳️ Social Media Sentiment Analysis During an Election")
st.write("Analyze social media sentiment using Text Mining and TextBlob.")

# -------------------------------
# Load Dataset
# -------------------------------
try:
    df = pd.read_csv("election_tweets.csv")
except FileNotFoundError:
    st.error("❌ election_tweets.csv not found!")
    st.stop()

# -------------------------------
# Sentiment Function
# -------------------------------
def get_sentiment(text):
    analysis = TextBlob(str(text))
    polarity = analysis.sentiment.polarity

    if polarity > 0:
        return "Positive 😊"
    elif polarity < 0:
        return "Negative 😠"
    else:
        return "Neutral 😐"

# -------------------------------
# Apply Sentiment Analysis
# -------------------------------
df["Sentiment"] = df["Tweet"].apply(get_sentiment)

# -------------------------------
# Dashboard Metrics
# -------------------------------
positive = len(df[df["Sentiment"] == "Positive 😊"])
negative = len(df[df["Sentiment"] == "Negative 😠"])
neutral = len(df[df["Sentiment"] == "Neutral 😐"])

st.subheader("📊 Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Tweets", len(df))
col2.metric("Positive", positive)
col3.metric("Negative", negative)
col4.metric("Neutral", neutral)

st.divider()

# -------------------------------
# Dataset
# -------------------------------
st.subheader("📋 Election Tweets Dataset")
st.dataframe(df, use_container_width=True)

st.divider()

# -------------------------------
# Pie Chart
# -------------------------------
counts = df["Sentiment"].value_counts()

fig1 = px.pie(
    values=counts.values,
    names=counts.index,
    title="Sentiment Distribution",
    hole=0.4
)

st.plotly_chart(fig1, use_container_width=True)

# -------------------------------
# Bar Chart
# -------------------------------
fig2 = px.bar(
    x=counts.index,
    y=counts.values,
    color=counts.index,
    labels={
        "x": "Sentiment",
        "y": "Number of Tweets"
    },
    title="Sentiment Count"
)

st.plotly_chart(fig2, use_container_width=True)

st.divider()

# -------------------------------
# User Input Analysis
# -------------------------------
st.subheader("✍️ Analyze Your Own Tweet")

user_text = st.text_area("Enter a tweet")

if st.button("Analyze Sentiment"):

    if user_text.strip() == "":
        st.warning("Please enter a tweet.")
    else:
        result = get_sentiment(user_text)

        if "Positive" in result:
            st.success(result)

        elif "Negative" in result:
            st.error(result)

        else:
            st.info(result)

st.divider()

# -------------------------------
# Filter Tweets
# -------------------------------
st.subheader("🔍 Filter Tweets")

option = st.selectbox(
    "Choose Sentiment",
    ["All", "Positive 😊", "Negative 😠", "Neutral 😐"]
)

if option == "All":
    filtered = df
else:
    filtered = df[df["Sentiment"] == option]

st.dataframe(filtered, use_container_width=True)

st.divider()

# -------------------------------
# Download Results
# -------------------------------
csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Analysis CSV",
    data=csv,
    file_name="sentiment_analysis.csv",
    mime="text/csv"
)

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown(
    "<center><h4>Election Sentiment Analysis using Text Mining | Streamlit Project</h4></center>",
    unsafe_allow_html=True
)