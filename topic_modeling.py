import inspect

if not hasattr(inspect, 'getargspec'):
    def _getargspec_shim(func):
        return inspect.getfullargspec(func)[:4]
    inspect.getargspec = _getargspec_shim

import pandas as pd
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from transformers import pipeline
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pymorphy2
import re
import nltk
from nltk.corpus import stopwords
from tqdm import tqdm

if torch.cuda.is_available():
    DEVICE_ID = 0
    print(f"{torch.cuda.get_device_name(0)}")
else:
    DEVICE_ID = -1

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

nltk.download('stopwords')
stop_words = set(stopwords.words('russian'))
morph = pymorphy2.MorphAnalyzer()

TEST_SIZE = 50 

KEYWORDS = {
    "credits": ["ипотек", "кредит", "ставк", "одобр", "страхов", "гашен", "платеж", "долг", "залог"],
    "cards_daily": ["карт", "кешбэк", "лимит", "грейс", "комисси", "перевод", "сбп", "списал", "банкомат"],
    "remote_services": ["приложен", "вход", "смс", "код", "лагает", "обновлен", "верси", "пароль", "вылетает", "сайт", "неудобно"],
    "service": ["сотрудни", "очередь", "офис", "менеджер", "отделени", "хамство", "горяч", "лини", "оператор"],
    "security": ["мошенни", "украли", "блокир", "115", "фз", "служб", "безопаснос", "арест", "взлом", "полици"]
}

TOPICS = list(KEYWORDS.keys())

TOPICS_MAPPING = {
    "credits": "Loan",
    "cards_daily": "Bank Card",
    "remote_services": "Mobile App",
    "service": "Customer Service",
    "security": "Fraud"
}

REVERSE_TOPICS_MAPPING = {v: k for k, v in TOPICS_MAPPING.items()}

def assign_topic_by_keywords(text):
    text = text.lower()
    for topic, words in KEYWORDS.items():
        if any(w in text for w in words):
            return topic
    return "other"

try:
    train_df = pd.read_csv("data/train_reviews.csv")
    test_df = pd.read_csv("data/test_reviews.csv")
except FileNotFoundError:
    exit()

train_df['topic'] = train_df['text'].apply(assign_topic_by_keywords)
test_df['topic'] = test_df['text'].apply(assign_topic_by_keywords)

train_df = train_df[train_df['topic'] != "other"]
test_df = test_df[test_df['topic'] != "other"].head(TEST_SIZE)

print(f"Train: {len(train_df)}, Test: {len(test_df)}")

def preprocess_text(text):
    text = re.sub(r'[^а-яА-ЯёЁ\s]', '', text.lower())
    words = text.split()
    clean_words = []
    for word in words:
        if word not in stop_words:
            normal_form = morph.parse(word)[0].normal_form
            clean_words.append(normal_form)
    return " ".join(clean_words)

print("Предобработка для SVM")
train_df['clean_text'] = train_df['text'].apply(preprocess_text)
test_df['clean_text'] = test_df['text'].apply(preprocess_text)


print("MODEL 1: SVM")

vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_df['clean_text'])
X_test = vectorizer.transform(test_df['clean_text'])
y_train = train_df['topic']
y_test = test_df['topic']

svm_model = LinearSVC()
svm_model.fit(X_train, y_train)

joblib.dump(svm_model, 'models/topic_svm_model.pkl')
joblib.dump(vectorizer, 'models/topic_vectorizer.pkl')
print("SVM сохранена.")

y_pred_svm = svm_model.predict(X_test)
f1_svm = f1_score(y_test, y_pred_svm, average='weighted')
print(f"SVM F1-Score: {f1_svm:.4f}")


print("MODEL 2: mDeBERTa (Zero-Shot)")
model_name = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

try:
    classifier = pipeline("zero-shot-classification", model=model_name, device=DEVICE_ID)
    classifier.save_pretrained("models/mdeberta_topic")
    print("mDeBERTa сохранена.")
except Exception as e:
    print(e)
    exit()

y_pred_bert = []
candidate_labels = list(TOPICS_MAPPING.values())

print("Запуск Zero-Shot")
# английские метки
results = classifier(test_df['text'].tolist(), 
                     candidate_labels=candidate_labels, 
                     hypothesis_template="Topic: {}",
                     multi_label=False,
                     batch_size=16)

for result in results:
    predicted_label_en = result['labels'][0]
    predicted_key = REVERSE_TOPICS_MAPPING[predicted_label_en]
    y_pred_bert.append(predicted_key)

f1_bert = f1_score(y_test, y_pred_bert, average='weighted')
print(f"mDeBERTa F1-Score: {f1_bert:.4f}")

print(f"1. SVM: {f1_svm:.4f}")
print(f"2. mDeBERTa: {f1_bert:.4f}")

print("ошибки mDeBERTa")
errors = 0
for text, true_lbl, pred_lbl in zip(test_df['text'], y_test, y_pred_bert):
    if true_lbl != pred_lbl:
        print(f"Текст: {text[:80]}...")
        print(f"Истина: {true_lbl} | Предсказание: {pred_lbl}")
        print("-" * 30)
        errors += 1
        if errors >= 5: break

def save_confusion_matrix(y_true, y_pred, title, filename):
    labels = sorted(list(set(y_true) | set(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('True')
    plt.xlabel('Pred')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"plots/{filename}")
    plt.close()

def save_classification_report_image(y_true, y_pred, title, filename):
    report_dict = classification_report(y_true, y_pred, output_dict=True)
    df_report = pd.DataFrame(report_dict).transpose()
    plt.figure(figsize=(10, 6))
    sns.heatmap(df_report.iloc[:, :-1], annot=True, cmap='RdBu_r', fmt='.2f', cbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"plots/{filename}")
    plt.close()

save_confusion_matrix(y_test, y_pred_svm, "SVM Topic Matrix", "topic_cm_svm.png")
save_classification_report_image(y_test, y_pred_svm, "SVM Topic Report", "topic_report_svm.png")

save_confusion_matrix(y_test, y_pred_bert, "mDeBERTa Topic Matrix", "topic_cm_mdeberta.png")
save_classification_report_image(y_test, y_pred_bert, "mDeBERTa Topic Report", "topic_report_mdeberta.png")

