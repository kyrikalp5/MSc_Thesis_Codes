from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import pandas as pd
import torch

# Load your CSV
# df = pd.read_csv("DataScience.csv")
df = pd.read_csv("Financial-QA-3k.csv")

# Model paths
base_model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
lora_model_dir = "./llama3-8B-QA-lora"
# lora_model_dir = "./llama3-8B-DS-lora" # use the model trained on DataSciense QA

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(lora_model_dir)
base_model = AutoModelForCausalLM.from_pretrained(base_model_name, device_map="auto")
model = PeftModel.from_pretrained(base_model, lora_model_dir)
model.eval()

# To store results
results = []

# Loop through the first 10 rows (or change as needed)
for index, row in df.head(20).iterrows():
    question = row["question"]
    answer = row["answer"]  # real answer

    messages = [{"role": "user", "content": question}]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=50)

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    ).strip()

    print(f"\nQuestion {index}: {question}")
    print(f"Real Answer {index}: {answer}")
    print(f"Model Answer {index}: {response}")

    # Save to results list
    results.append({
        "Question": question,
        "Real Answer": answer,
        "Model Answer": response
    })

# Convert to DataFrame
df_results = pd.DataFrame(results)

# Save to Excel
output_file = "llama_QA_finetuned_model_responses.xlsx"
df_results.to_excel(output_file, index=False)

print(f"\nSaved all results to {output_file}")
