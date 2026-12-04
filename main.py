from dotenv import load_dotenv
from transformers import pipeline

load_dotenv()  # Automatically sets HF_TOKEN in the environment

generator = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct")

messages = [
    {"role": "system", "content": "You are a concise, helpful assistant."},
    {"role": "user", "content": "Give me 3 tips for writing clean Python functions."},
]

output = generator(messages, max_new_tokens=1000, temperature=0.9)
print(output[0]["generated_text"][-1]["content"])
