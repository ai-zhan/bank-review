import torch
import soundfile as sf
from faster_whisper import WhisperModel
from pydub import AudioSegment
from pydub.generators import WhiteNoise
import os
import jiwer
import sys

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if torch.cuda.is_available() else "int8"
WHISPER_SIZE = "medium" 

print(f"Запуск на устройстве: {DEVICE.upper()}")

def setup_models():
    print("Загрузка модели Silero TTS")
    local_file = 'model_tts.pt'
    
    if not os.path.isfile(local_file):
        torch.hub.download_url_to_file('https://models.silero.ai/models/tts/ru/v4_ru.pt', local_file)
    
    tts_model = torch.package.PackageImporter(local_file).load_pickle("tts_models", "model")
    tts_model.to(DEVICE)
    
    print(f"Загрузка модели Whisper ({WHISPER_SIZE})...")
    asr_model = WhisperModel(WHISPER_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    
    return tts_model, asr_model

def generate_clean_audio(tts_model, text, filename="step1_clean.wav"):
    print(f"Генерация аудио для текста: '{text[:30]}...'")
    sample_rate = 48000
    audio = tts_model.apply_tts(text=text, speaker='xenia', sample_rate=sample_rate)
    
    sf.write(filename, audio, sample_rate)
    return filename

def add_noise_and_degrade(input_file, output_file="step2_phone.wav"):
    """Имитация телефонного звонка (8kHz + Шум)"""
    
    try:
        audio = AudioSegment.from_wav(input_file)
        

        noise = WhiteNoise().to_audio_segment(duration=len(audio), volume=-40.0)
        
        mixed = audio.overlay(noise)
        
        mixed = mixed.set_frame_rate(8000).set_channels(1)
        
        mixed.export(output_file, format="wav")
        return output_file
    except FileNotFoundError:
        sys.exit(1)

def transcribe(asr_model, audio_path):
    """Распознавание речи"""
    segments, _ = asr_model.transcribe(audio_path, beam_size=5, language="ru")
    return " ".join([segment.text for segment in segments])

def analyze_risk(text):
    """Бизнес-логика"""
    risk_keywords = ["суд", "жалоб", "проблем", "украл", "верните", "цб", "полиция"]
    text_lower = text.lower()
    found_keywords = [word for word in risk_keywords if word in text_lower]
    
    risk_level = "🟢 Низкий"
    if len(found_keywords) == 1: risk_level = "🟡 Средний"
    if len(found_keywords) >= 2: risk_level = "🔴 ВЫСОКИЙ (Эскалация)"
    
    return risk_level, found_keywords

def main():
    # 1. Инициализация
    tts, asr = setup_models()
    
    # 2. Входные данные
    original_text = "Здравствуйте. У меня украли деньги с карты! Я буду жаловаться в суд и Центробанк."
    
    # 3. Пайплайн
    clean_path = generate_clean_audio(tts, original_text)
    noisy_path = add_noise_and_degrade(clean_path)
    
    recognized_text = transcribe(asr, noisy_path)
    
    # 4. Результаты
    print("\n" + "="*40)
    print("РЕЗУЛЬТАТЫ АНАЛИЗА")
    print("="*40)
    print(f"📝 Оригинал:   {original_text}")
    print(f"📝 Распознано: {recognized_text}")
    
    wer = jiwer.wer(original_text, recognized_text)
    print(f"📊 Ошибка (WER): {wer:.2f}")
    
    risk, triggers = analyze_risk(recognized_text)
    print(f"🚨 Риск: {risk}")
    if triggers:
        print(f"🔍 Триггеры: {triggers}")
        
    # Удаление временных файлов (опционально)
    # os.remove(clean_path)
    # os.remove(noisy_path)

if __name__ == "__main__":
    main()