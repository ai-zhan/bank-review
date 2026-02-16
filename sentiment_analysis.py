import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from transformers import pipeline
from tqdm import tqdm
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pymorphy2
import re
import nltk
from nltk.corpus import stopwords
import inspect

if not hasattr(inspect, 'getargspec'):
    def _getargspec_shim(func):
        return inspect.getfullargspec(func)[:4]
    
    inspect.getargspec = _getargspec_shim
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

nltk.download('stopwords')
stop_words = set(stopwords.words('russian'))
morph = pymorphy2.MorphAnalyzer()

TEST_SIZE = 200  

train_df = pd.read_csv("data/train_reviews.csv")
test_df = pd.read_csv("data/test_reviews.csv").head(TEST_SIZE)

def prepare_data(df):
    df = df[df['label'].isin([1, 2, 4, 5])].copy()
    df['sentiment'] = df['label'].apply(lambda x: 0 if x <= 2 else 1)
    return df

train_df = prepare_data(train_df)
test_df = prepare_data(test_df)

print(f"Тестовая выборка: {len(test_df)} строк")

def preprocess_text(text):
    text = re.sub(r'[^а-яА-ЯёЁ\s]', '', text.lower())
    words = text.split()
    clean_words = []
    for word in words:
        if word not in stop_words:
            normal_form = morph.parse(word)[0].normal_form
            clean_words.append(normal_form)
    return " ".join(clean_words)

train_df['clean_text'] = train_df['text'].apply(preprocess_text)
test_df['clean_text'] = test_df['text'].apply(preprocess_text)


print("MODEL 1: Logistic Regression")

vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_df['clean_text'])
X_test = vectorizer.transform(test_df['clean_text'])
y_train = train_df['sentiment']
y_test = test_df['sentiment']

clf_classic = LogisticRegression(max_iter=1000)
clf_classic.fit(X_train, y_train)

joblib.dump(clf_classic, 'models/sentiment_model.pkl')
joblib.dump(vectorizer, 'models/sentiment_vec.pkl')
print("LogReg сохранена в models/")

y_pred_classic = clf_classic.predict(X_test)
f1_classic = f1_score(y_test, y_pred_classic)
print(f"LogReg F1-Score: {f1_classic:.4f}")


print("MODEL 2: RuBERT")

try:
    pipe = pipeline("text-classification", model="blanchefort/rubert-base-cased-sentiment", device=-1)
    
    pipe.save_pretrained("models/rubert_sentiment_pipeline")
    print("RuBERT сохранена в models/")
    
except Exception as e:
    print(e)
    exit()

y_pred_bert = []

label_map = {
    'NEGATIVE': 0, 
    'NEUTRAL': 0,  
    'POSITIVE': 1
} 

for text in tqdm(test_df['text']):
    pred = pipe(text[:512])[0]
    label_str = pred['label']
    y_pred_bert.append(label_map.get(label_str, 0))

f1_bert = f1_score(y_test, y_pred_bert)
print(f"BERT F1-Score: {f1_bert:.4f}")

print(f"1. Logistic Regression: {f1_classic:.4f}")
print(f"2. RuBERT Transformer:  {f1_bert:.4f}")

def save_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Neg', 'Pos'], yticklabels=['Neg', 'Pos'])
    plt.title(title)
    plt.ylabel('True')
    plt.xlabel('Pred')
    plt.tight_layout()
    plt.savefig(f"plots/{filename}")
    plt.close()

def save_classification_report_image(y_true, y_pred, title, filename):
    report_dict = classification_report(y_true, y_pred, output_dict=True)
    df_report = pd.DataFrame(report_dict).transpose()
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(df_report.iloc[:, :-1], annot=True, cmap='RdBu_r', fmt='.2f', cbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"plots/{filename}")
    plt.close()

save_confusion_matrix(y_test, y_pred_classic, "LogReg Matrix", "cm_logreg.png")
save_classification_report_image(y_test, y_pred_classic, "LogReg Report", "report_logreg.png")

save_confusion_matrix(y_test, y_pred_bert, "RuBERT Matrix", "cm_bert.png")
save_classification_report_image(y_test, y_pred_bert, "RuBERT Report", "report_bert.png")

print("Графики сохранены в папку plots/")