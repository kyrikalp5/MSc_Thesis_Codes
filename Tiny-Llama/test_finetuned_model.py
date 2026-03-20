from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

base_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
lora_model_dir = "./tinyllama-riddle-lora"

tokenizer = AutoTokenizer.from_pretrained(lora_model_dir)
base_model = AutoModelForCausalLM.from_pretrained(base_model_name, device_map="auto")
model = PeftModel.from_pretrained(base_model, lora_model_dir)
model.eval()

riddles = [
    "What has a head and a tail that are only made of gold?",
    "I speak without a mouth and hear without ears. I have no body, but I come alive with the wind. What am I?",
    "The more you take, the more you leave behind. What am I?",
    "I have cities, but no houses. I have mountains, but no trees. I have water, but no fish. What am I?",
    "I have branches, but no fruit, trunk or leaves. What am I?",
    "What is always in front of you but can't be seen?",
    "What goes up but never comes down?",
    "What has a face and two hands but no arms or legs?",
    "What has many keys but can't open a single lock?",
    "What runs around a house but doesn't move?"
]

for i, riddle in enumerate(riddles, 1):
    messages = [{"role": "user", "content": riddle}]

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
    )

    print(f"\nRiddle {i}: {riddle}")
    print(f"Answer {i}: {response}")
