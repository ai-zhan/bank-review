import pandas as pd
import joblib
import os
import pymorphy2
import re
import nltk
from nltk.corpus import stopwords
from tqdm import tqdm
from risk_logic import calculate_risk 

import inspect

if not hasattr(inspect, 'getargspec'):
    def _getargspec_shim(func):
        return inspect.getfullargspec(func)[:4]
    inspect.getargspec = _getargspec_shim


TEST_SIZE = 500 
OUTPUT_FILE = "data/risk_report.csv"

nltk.download('stopwords')
stop_words = set(stopwords.words('russian'))
morph = pymorphy2.MorphAnalyzer()


try:
    sent_model = joblib.load('models/sentiment_model.pkl')
    sent_vec = joblib.load('models/sentiment_vec.pkl')
    
    topic_model = joblib.load('models/topic_svm_model.pkl')
    topic_vec = joblib.load('models/topic_vectorizer.pkl')
    
    df = pd.read_csv("data/test_reviews.csv").head(TEST_SIZE)
    print("✅ Модели загружены!")
except FileNotFoundError as e:
    exit()

def preprocess_text(text):
    text = str(text)
    text = re.sub(r'[^а-яА-ЯёЁ\s]', '', text.lower())
    words = text.split()
    clean_words = []
    for word in words:
        if word not in stop_words:
            normal_form = morph.parse(word)[0].normal_form
            clean_words.append(normal_form)
    return " ".join(clean_words)

print("🧹 Предобработка текстов...")
df['clean_text'] = df['text'].apply(preprocess_text)

print("🚀 Запуск анализа рисков...")

results = []

for index, row in tqdm(df.iterrows(), total=len(df)):
    text = row['text']
    clean_text = row['clean_text']
    
    # (0 - Негатив, 1 - Позитив)
    sent_pred = sent_model.predict(sent_vec.transform([clean_text]))[0]
    
    # (credits, security, etc.)
    topic_pred = topic_model.predict(topic_vec.transform([clean_text]))[0]
    
    # бизнес-логика риска
    risk_info = calculate_risk(text, sent_pred, topic_pred)
    
    results.append({
        "Text": text[:1000] + "...",
        "Sentiment": "Positive" if sent_pred == 1 else "Negative",
        "Topic": topic_pred,
        "Risk_Level": risk_info['level'],
        "Risk_Reason": risk_info['description']
    })

report_df = pd.DataFrame(results)
report_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')

