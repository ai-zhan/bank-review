import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import os

os.makedirs("data", exist_ok=True)

dataset = load_dataset("Romjiik/Russian_bank_reviews", split="train")
df = pd.DataFrame(dataset)

df = df.rename(columns={'review': 'text', 'rating_value': 'label'})

df = df.dropna(subset=['text', 'label'])

print(f" Всего загружено строк: {len(df)}")


train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

train_df.to_csv("data/train_reviews.csv", index=False)
test_df.to_csv("data/test_reviews.csv", index=False)

print(f"   - Обучающая выборка (train): {len(train_df)} строк")
print(f"   - Тестовая выборка (test): {len(test_df)} строк")