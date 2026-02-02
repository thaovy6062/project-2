import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from wordcloud import WordCloud, STOPWORDS, ImageColorGenerator

# Load dataset from CSV file
data = pd.read_csv("omicron.csv")
print(data.head())
print(data.isnull().sum())

# Import additional libraries for text preprocessing
import nltk
import re
nltk.download('stopword')
stemmer = nltk.SnowballStemmer("english")
from nltk.corpus import stopwords
import string
stopword = set(stopwords.words('english'))

# Define a function to clean text data 
def clean(text):
    text = str(text).lower()
    text = re.sub('\[.*?\]', '',text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    text = [word for word in text.split(' ') if word not in stopword]
    text = " ".join(text)
    return text

# Apply cleaning function to the 'text' column in dataset
data['text'] = data['text'].apply(clean)

# Generate word cloud from the cleaned text 
text = " ".join(i for i in data.text)
stopwords = set(STOPWORDS)
wordcloud = WordCloud(stopwords=stopwords, background_color="white").generate(text)
plt.figure(figsize=(15, 10))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.show()

# Perform sentiment analysis using VADER
nltk.download('vader_lexicon')
sentiment = SentimentIntensityAnalyzer()

# Extract sentiment scores for each text entry
data["positive"] = [sentiment.polarity_scores(i)["pos"] for i in data["text"]]
data["negative"] = [sentiment.polarity_scores(i)["neg"] for i in data["text"]]
data["neutral"] = [sentiment.polarity_scores(i)["neu"] for i in data["text"]]

# Keep only relevant columns
data = data[["text", "positive", "negative", "neutral"]]
print(data.head())
results

# Sum up sentiment scores across all text entries
x = data["positive"]
y = data["negative"]
z = data["neutral"]

# Define function to determine overall sentiment
def sentiment_label(x, y, z):
    if (x > y) and (x > z):
        return "Positive"
    elif (y > x) and (y > z):
        return "Negative"
    else:
        return "Neutral"

# Call function with aggregated sentiment scores
sentiment_result = sentiment_label(x.sum(), y.sum(), z.sum())
print("Overall Sentiment:", sentiment_result)
