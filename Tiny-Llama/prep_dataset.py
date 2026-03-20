import pandas as pd
import json

df = pd.read_csv("Riddles.csv")

data = []

for index, row in df.iterrows():
    item = {
        "messages": [
            {"role": "user", "content": row["Riddle"]},
            {"role": "assistant", "content": row["Answer"]}
        ]
    }
    data.append(item)

# Write JSONL file
with open("dataRiddles.json", "w", encoding="utf-8") as f:
    for entry in data:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
