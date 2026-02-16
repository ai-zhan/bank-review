import inspect

if not hasattr(inspect, 'getargspec'):
    def _getargspec_shim(func):
        return inspect.getfullargspec(func)[:4]
    inspect.getargspec = _getargspec_shim

import streamlit as st
import joblib
import os
import torch
import numpy as np
from faster_whisper import WhisperModel
import pymorphy2
import re
import nltk
from nltk.corpus import stopwords
# Импортируем нашу бизнес-логику из соседнего файла
from risk_logic import calculate_risk

# === НАСТРОЙКИ СТРАНИЦЫ ===
st.set_page_config(
    page_title="Bank AI Analytics", 
    layout="wide", 
    page_icon="🏦",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_nlp_tools():
    nltk.download('stopwords')
    stop_words = set(stopwords.words('russian'))
    morph = pymorphy2.MorphAnalyzer()
    return stop_words, morph

stop_words, morph = load_nlp_tools()

# === КЭШИРОВАНИЕ ЗАГРУЗКИ МОДЕЛЕЙ ===
@st.cache_resource
def load_models():
    print("⏳ Загрузка моделей в память...")
    
    # 1. ASR (Whisper)
    # Если есть GPU, используем его
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    try:
        asr_model = WhisperModel("small", device=device, compute_type=compute_type)
        
        sent_model = joblib.load('models/sentiment_model.pkl')
        sent_vec = joblib.load('models/sentiment_vec.pkl')
        
        topic_model = joblib.load('models/topic_svm_model.pkl')
        topic_vec = joblib.load('models/topic_vectorizer.pkl')
        
        return asr_model, sent_model, sent_vec, topic_model, topic_vec
        
    except Exception as e:
        return None, None, None, None, None

asr, sent_clf, sent_tfidf, topic_clf, topic_tfidf = load_models()

if not asr:
    st.stop()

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


with st.sidebar:
    st.header("О проекте")
    st.info(
        """
        **NLP Pipeline:**
        1. **ASR:** Whisper (Small)
        2. **Sentiment:** Logistic Regression (TF-IDF)
        3. **Topic:** Linear SVM (TF-IDF)
        4. **Logic:** Risk Management Rules
        """
    )
    st.caption("NLP Project")

st.title("🎙️ Интеллектуальная обработка обращений")
st.markdown("##### Система анализа банковских звонков в реальном времени")

col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.subheader("1. Источник звука")
    
    tab1, tab2 = st.tabs(["🎤 Запись", "📂 Загрузка"])
    
    target_audio = None
    
    with tab1:
        audio_mic = st.audio_input("Нажмите для записи")
        if audio_mic:
            target_audio = audio_mic
            
    with tab2:
        audio_file = st.file_uploader("Загрузить файл (WAV, MP3)", type=["wav", "mp3"])
        if audio_file:
            target_audio = audio_file

# Логика обработки
if target_audio:
    with col2:
        st.subheader("2. Результаты анализа")
        
        # Контейнер для статуса
        status_box = st.empty()
        
        try:
            status_box.info("🎧 Слушаю и распознаю текст (Whisper)...")
            
            # Сохраняем временный файл
            with open("temp_app_audio.wav", "wb") as f:
                f.write(target_audio.read())
            
            segments, _ = asr.transcribe("temp_app_audio.wav", language="ru")
            text = " ".join([s.text for s in segments])
            
            # Шаг 2: Анализ текста
            if text:
                status_box.info("🧠 Анализирую смысл и риски...")
                
                # Предобработка
                clean_text = preprocess_text(text)
                
                # Предсказания
                sent_pred = sent_clf.predict(sent_tfidf.transform([clean_text]))[0]
                topic_pred = topic_clf.predict(topic_tfidf.transform([clean_text]))[0]
                
                # Расчет риска через внешний модуль
                risk_info = calculate_risk(text, sent_pred, topic_pred)
                
                status_box.empty() # Убираем плашку загрузки
                
                # === ВИЗУАЛИЗАЦИЯ ===
                
                # Блок с текстом
                st.text_area("Распознанный текст:", value=text, height=120)
                
                # Метрики
                m1, m2, m3 = st.columns(3)
                
                # Красивый вывод сентимента
                sent_label = "😊 Позитив" if sent_pred == 1 else "😡 Негатив"
                m1.metric("Тональность", sent_label)
                
                # Красивый вывод темы (перевод ключей)
                topic_map = {
                    "credits": "Кредиты", "cards_daily": "Карты", 
                    "remote_services": "Приложение", "service": "Обслуживание", 
                    "security": "Безопасность"
                }
                m2.metric("Тема", topic_map.get(topic_pred, topic_pred))
                
                # Риск
                m3.metric("Уровень риска", risk_info['level'])
                
                # Алерт с цветом
                msg = f"**{risk_info['level']}**: {risk_info['description']}"
                
                if risk_info['color'] == 'red':
                    st.error(msg, icon="🚨")
                elif risk_info['color'] == 'orange':
                    st.warning(msg, icon="🔥")
                elif risk_info['color'] == 'yellow':
                    st.warning(msg, icon="⚠️")
                else:
                    st.success(msg, icon="✅")
            
            else:
                st.warning("Не удалось распознать речь. Попробуйте говорить громче.")
                
        except Exception as e:
            st.error(f"Произошла ошибка обработки: {e}")