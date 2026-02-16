import os
import torch
import soundfile as sf
import pandas as pd
from datasets import load_dataset
import re

COUNT = 10  
OUTPUT_FOLDER = "generated_audio"
CSV_FILENAME = "data/reviews_dataset.csv"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs("data", exist_ok=True)

print("Загрузка модели TTS")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
local_file = 'model_tts.pt'
if not os.path.isfile(local_file):
    torch.hub.download_url_to_file('https://models.silero.ai/models/tts/ru/v4_ru.pt', local_file)
tts_model = torch.package.PackageImporter(local_file).load_pickle("tts_models", "model")
tts_model.to(device)

def generate_wav(text, filename):
    sample_rate = 48000
    text = text[:900] 
    audio = tts_model.apply_tts(text=text, speaker='xenia', sample_rate=sample_rate)
    sf.write(filename, audio, sample_rate)


ds = load_dataset("Romjiik/Russian_bank_reviews", split="train", streaming=True)

data_list = []
counter = 0

print(f"Генерация аудио для {COUNT} отзывов")

for sample in ds:
    text = sample.get('review', '') 
    rating = sample.get('rating_value', '0')
    
    if not text:
        continue
        

    if 60 < len(text) < 500:
        clean_text = re.sub(r'[^\w\s\.,!?]', '', text)
        
        filename = f"review_{counter:03d}.wav"
        filepath = os.path.join(OUTPUT_FOLDER, filename)
        
        try:
            generate_wav(clean_text, filepath)
            
            data_list.append({
                "id": counter,
                "text": clean_text,       
                "rating": rating,           
                "audio_file": filepath      
            })
            
            print(f"[{counter+1}/{COUNT}] Обработан отзыв: {filename}")
            counter += 1
        except Exception as e:
            print(f"Ошибка при генерации аудио {counter}: {e}")

    if counter >= COUNT:
        break

df = pd.DataFrame(data_list)
df.to_csv(CSV_FILENAME, index=False)

print(f"Данные сохранены в '{CSV_FILENAME}'")
print(f"Аудиофайлы лежат в '{OUTPUT_FOLDER}'")