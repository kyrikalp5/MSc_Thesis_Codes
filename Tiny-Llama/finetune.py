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
dataset = load_dataset("json", data_files="dataRiddles.json")["train"]

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)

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
    # Tokenize the full chat text
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        max_length=512,
        padding="max_length"
    )

    input_ids = tokenized["input_ids"]
    labels = [-100] * len(input_ids)  # Initialize all to -100 (ignore)

    # Find the assistant start token
    assistant_start_token = tokenizer.convert_tokens_to_ids("<|assistant|>")
    
    try:
        # Find the first occurrence of the assistant token
        start_idx = input_ids.index(assistant_start_token)
    except ValueError:
        # If no assistant token found, mask nothing
        tokenized["labels"] = labels
        return tokenized

    # Mask all tokens from assistant start to the end (the model will learn to predict this)
    labels[start_idx:] = input_ids[start_idx:]

    # Mask padding tokens
    labels = [
        token if token != tokenizer.pad_token_id else -100
        for token in labels
    ]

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
    output_dir="./tinyllama-chat-finetuned",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=6,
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
model.save_pretrained("./tinyllama-riddle-lora")
tokenizer.save_pretrained("./tinyllama-riddle-lora")
