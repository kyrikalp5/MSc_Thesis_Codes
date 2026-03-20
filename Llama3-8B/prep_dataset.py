import pandas as pd
import json

df = pd.read_csv("Financial-QA-3k.csv")
# df = pd.read_csv("DataSciense.csv")

data = []

for index, row in df.iterrows():
    item = {
        "messages": [
            {"role": "user", "content": str(row["question"])},
            {"role": "assistant", "content": str(row["answer"])}
        ]
    }
    data.append(item)

# Write JSONL file
with open("financialQA.json", "w", encoding="utf-8") as f:
    for entry in data:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
