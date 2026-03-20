from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import pandas as pd

# Load your dataset
# df = pd.read_csv("DataScience.csv")
df = pd.read_csv("Financial-QA-3k.csv")

# Load model and tokenizer
model_name = "meta-llama/Meta-Llama-3-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
model.eval()

# Store results here
results = []

# Loop through the first 10 rows of your dataset
for index, row in df.head(20).iterrows():
    question = row["question"]
    real_answer = row["answer"]

    # Prepare the input
    messages = [{"role": "user", "content": question}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    # Generate model response
    outputs = model.generate(**inputs, max_new_tokens=50)
    model_response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    ).strip()

    # Print for verification
    print(f"\nRow {index+1}")
    print(f"Question: {question}")
    print(f"Real Answer: {real_answer}")
    print(f"Model Answer: {model_response}")

    # Save to results list
    results.append({
        "Question": question,
        "Real Answer": real_answer,
        "Model Answer": model_response
    })

# Convert to DataFrame
df_results = pd.DataFrame(results)

# Save to Excel
output_file = "llama_QA_no_finetuned_model_responses.xlsx"
df_results.to_excel(output_file, index=False)

print(f"\nSaved first 20 rows with model responses to {output_file}")
