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
from transformers import pipeline
import pymorphy2
import re
import nltk
from nltk.corpus import stopwords
from risk_logic import calculate_risk

st.set_page_config(
    page_title="Bank AI Analytics (Zero-Shot)", 
    layout="wide", 
    page_icon="🤖",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_nlp_tools():
    nltk.download('stopwords')
    stop_words = set(stopwords.words('russian'))
    morph = pymorphy2.MorphAnalyzer()
    return stop_words, morph

stop_words, morph = load_nlp_tools()

# === КЭШИРОВАНИЕ МОДЕЛЕЙ ===
@st.cache_resource
def load_models():
    print("⏳ Загрузка моделей в память...")
    
    # Определяем устройство (GPU/CPU)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device_id = 0 if device_str == "cuda" else -1
    compute_type = "float16" if device_str == "cuda" else "int8"
    
    try:
        # 1. ASR (Whisper)
        asr_model = WhisperModel("small", device=device_str, compute_type=compute_type)
        
        # 2. Sentiment (LogReg - Классика)
        sent_model = joblib.load('models/sentiment_model.pkl')
        sent_vec = joblib.load('models/sentiment_vec.pkl')
        
        # 3. Topic (Zero-Shot Transformer - вместо SVM)
        # Пытаемся загрузить локальную модель (mDeBERTa или BART), которую сохранили в compare_topic.py
        # Если папки нет, попробуем загрузить из HuggingFace (как запасной вариант)
        model_path = "models/mdeberta_topic" 
        if not os.path.exists(model_path):
             # Если вдруг вы сохраняли как bart_large_topic, поменяйте путь
             model_path = "models/bart_large_topic"
             
        # Загружаем Pipeline
        topic_classifier = pipeline("zero-shot-classification", model=model_path, device=device_id)
        
        return asr_model, sent_model, sent_vec, topic_classifier
        
    except Exception as e:
        st.error(f"Ошибка при загрузке моделей: {e}")
        return None, None, None, None

# Загружаем модели
asr, sent_clf, sent_tfidf, topic_classifier = load_models()

if not asr:
    st.stop()

# === ФУНКЦИЯ ПРЕДОБРАБОТКИ (Только для LogReg!) ===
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

# === НАСТРОЙКИ ZERO-SHOT ===
# Те же метки, что давали хороший результат в тесте
TOPICS_MAPPING = {
    "credits": "Loan",              # Кредиты
    "cards_daily": "Bank Card",     # Карты
    "remote_services": "Mobile App",# Приложение
    "service": "Customer Service",  # Обслуживание
    "security": "Fraud"             # Безопасность
}
# Список меток для подачи в модель ("Loan", "Fraud"...)
CANDIDATE_LABELS = list(TOPICS_MAPPING.values())
# Обратный маппинг ("Loan" -> "credits") для риск-логики
REVERSE_MAPPING = {v: k for k, v in TOPICS_MAPPING.items()}


# === ИНТЕРФЕЙС ===

with st.sidebar:
    st.header("Архитектура")
    st.success("ASR: Whisper Small")
    st.info("Sentiment: LogReg (Classic)")
    st.warning("Topic: Transformer (Zero-Shot)") # Показываем, что теперь тут Нейросеть
    st.error("Risk Logic: Hard Rules")

st.title("🎙️ Банковский AI-Анализатор")
st.markdown("##### Гибридная система: Whisper + Classic ML + Transformers")

col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.subheader("1. Аудио")
    tab1, tab2 = st.tabs(["🎤 Микрофон", "📂 Файл"])
    target_audio = None
    
    with tab1:
        audio_mic = st.audio_input("Запись голоса")
        if audio_mic: target_audio = audio_mic
    with tab2:
        audio_file = st.file_uploader("Загрузка (WAV/MP3)", type=["wav", "mp3"])
        if audio_file: target_audio = audio_file

if target_audio:
    with col2:
        st.subheader("2. Результаты AI")
        status = st.empty()
        
        try:
            # 1. Транскрибация
            status.info("🎧 Слушаю (Whisper)...")
            with open("temp_app_audio.wav", "wb") as f:
                f.write(target_audio.read())
            
            segments, _ = asr.transcribe("temp_app_audio.wav", language="ru")
            text = " ".join([s.text for s in segments])
            
            if text:
                status.info("🧠 Думаю (LogReg + Transformer)...")
                
                # --- SENTIMENT (Classic ML) ---
                # Ему нужен ЛЕММАТИЗИРОВАННЫЙ текст
                clean_text = preprocess_text(text)
                sent_pred = sent_clf.predict(sent_tfidf.transform([clean_text]))[0]
                
                # --- TOPIC (Zero-Shot Transformer) ---
                # Ему нужен СЫРОЙ текст с контекстом!
                # Используем шаблон гипотезы для улучшения точности
                res = topic_classifier(text, CANDIDATE_LABELS, multi_label=True, 
                                     hypothesis_template="Topic of this review: {}.")
                
                predicted_label_en = res['labels'][0] # Например "Fraud"
                confidence = res['scores'][0]         # Уверенность модели
                
                # Переводим "Fraud" -> "security" для бизнес-логики
                topic_key = REVERSE_MAPPING[predicted_label_en]
                
                # --- RISK LOGIC ---
                risk_info = calculate_risk(text, sent_pred, topic_key)
                
                status.empty()
                
                # --- ВЫВОД ---
                st.text_area("Текст:", value=text, height=100)
                
                m1, m2, m3 = st.columns(3)
                
                # Тональность
                sent_label = "😊 Позитив" if sent_pred == 1 else "😡 Негатив"
                m1.metric("Тональность", sent_label)
                
                # Тема (с переводом для красоты)
                topic_ru_map = {
                    "credits": "Кредиты", "cards_daily": "Карты", 
                    "remote_services": "Приложение", "service": "Обслуживание", 
                    "security": "Безопасность"
                }
                topic_display = topic_ru_map.get(topic_key, topic_key)
                m2.metric("Тема (AI)", topic_display, help=f"Уверенность: {confidence:.2f}")
                
                # Риск
                m3.metric("Риск", risk_info['level'])
                
                # Алерт
                msg = f"**{risk_info['level']}**: {risk_info['description']}"
                if risk_info['color'] == 'red': st.error(msg, icon="🚨")
                elif risk_info['color'] == 'orange': st.warning(msg, icon="🔥")
                elif risk_info['color'] == 'yellow': st.warning(msg, icon="⚠️")
                else: st.success(msg, icon="✅")
                
                # Для отладки (показать, что работает именно Zero-Shot)
                with st.expander("Детали модели (Transformer)"):
                    st.write(f"Raw Label: **{predicted_label_en}**")
                    st.write(f"Confidence: **{confidence:.4f}**")
                    st.progress(confidence)

            else:
                st.warning("Речь не распознана.")
                
        except Exception as e:
            st.error(f"Ошибка: {e}")