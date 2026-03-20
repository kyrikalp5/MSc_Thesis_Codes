from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model
import torch

# -----------------------------
# Load dataset
# -----------------------------
dataset = load_dataset("json", data_files="financialQA.json")["train"]
# dataset = load_dataset("json", data_files="DataSciense.json")["train"]

model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# -----------------------------
# Format chat into text
# -----------------------------
def format_chat(example):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False
    )
    return {"text": text}

dataset = dataset.map(format_chat)

# -----------------------------
# Tokenize + MASK
# -----------------------------
def tokenize_and_mask(example):
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        max_length=512,
        padding="max_length"
    )

    labels = [-100] * len(tokenized["input_ids"])

    # find assistant text in raw string
    assistant_start = example["text"].find("<|assistant|>")
    if assistant_start != -1:
        assistant_ids = tokenizer(example["text"][assistant_start:], truncation=True)["input_ids"]
        labels[-len(assistant_ids):] = assistant_ids

    tokenized["labels"] = labels
    return tokenized

tokenized_dataset = dataset.map(tokenize_and_mask)

# -----------------------------
# Load base model (8-bit)
# -----------------------------
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_8bit=True,
    device_map="auto"
)

# -----------------------------
# LoRA configuration (FIXED)
# -----------------------------
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# -----------------------------
# Training arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./llama3-8B-QA-finetuned", # Create another dir for DataSciense training
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=16,
    learning_rate=1e-4,
    fp16=True,
    logging_steps=10,
    save_steps=1000,
    save_total_limit=2,
    report_to="none"
)

# -----------------------------
# Data collator
# -----------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)

trainer.train()

# -----------------------------
# Save LoRA adapter
# -----------------------------
model.save_pretrained("./llama3-8B-QA-lora") # Change name DataSciense training
tokenizer.save_pretrained("./llama3-8B-QA-lora") # Change name for DataSciense training
