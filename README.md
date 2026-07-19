# Social Media Opinion Mining using Machine Learning

## Project Overview

This project is a Machine Learning-based Sentiment Analysis system that analyzes social media comments or tweets and predicts whether the sentiment is Positive, Negative, Neutral, or Irrelevant. The project uses Natural Language Processing (NLP) techniques for text preprocessing and Logistic Regression for sentiment classification. A Streamlit dashboard is also developed to provide an interactive user interface.


## Objectives

- Analyze social media opinions automatically.
- Perform text preprocessing using NLP techniques.
- Train a Machine Learning model for sentiment prediction.
- Visualize sentiment distribution.
- Deploy the model using Streamlit.


## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Streamlit
- Pickle


## Dataset

The dataset contains social media comments/tweets along with their sentiment labels.

Example columns:

- Tweet
- Sentiment

Possible sentiment classes:

- Positive
- Negative
- Neutral
- Irrelevant


## Project Workflow

1. Data Loading
2. Basic EDA
3. Data Cleaning
4. Text Preprocessing
5. Feature Extraction using TF-IDF
6. Train-Test Split
7. Logistic Regression Model Training
8. Model Evaluation
9. Save Model using Pickle
10. Streamlit Dashboard Deployment


## Data Preprocessing

The following preprocessing techniques are applied:

- Lowercase Conversion
- URL Removal
- Mention Removal (@username)
- Hashtag Removal (#)
- Number Removal
- Punctuation Removal
- Emoji Removal
- Stopword Removal


## Machine Learning Model

Algorithm Used:

- Logistic Regression

Feature Extraction:

- TF-IDF (Term Frequency–Inverse Document Frequency)

Evaluation Metric:

- Accuracy Score


## Visualization

The project includes:

- Actual Sentiment Distribution (Bar Graph)
- Predicted Sentiment Distribution (Bar Graph)


## Streamlit Dashboard Features

- User Text Input
- Sentiment Prediction
- Prediction History
- Bar Graph Visualization
- Download Prediction Report


## Project Structure

```
Social_Media_Opinion_Mining/
│
├── Social_Media_Opinion_Mining.ipynb
├── dashboard.py
├── twitter_training.csv
├── tfidf.pkl
├── sentiment_model.pkl
├── requirements.txt
└── README.md
```


## How to Run

### 1. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 2. Run Streamlit

```bash
streamlit run dashboard.py
```


## Expected Output

- Predicts sentiment of social media comments.
- Displays Positive, Negative, Neutral, or Irrelevant sentiment.
- Shows sentiment distribution using bar graphs.
- Provides an interactive Streamlit dashboard.


## Future Enhancements

- Deep Learning using LSTM/BERT
- Real-time Twitter API Integration
- Multi-language Sentiment Analysis
- Live Social Media Monitoring
- Better Dashboard with Analytics


## Conclusion

This project demonstrates the use of Natural Language Processing (NLP) and Machine Learning for sentiment analysis of social media text. It successfully classifies user opinions into different sentiment categories using TF-IDF feature extraction and Logistic Regression. The Streamlit dashboard makes the application interactive and user-friendly, making it suitable for educational purposes and real-world sentiment analysis applications.


## Developed By

**Prerna**
