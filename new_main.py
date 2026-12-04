import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def generate_text(prompt: str, system_prompt: str = "You are a helpful assistant.", stream: bool = False):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=0.7,
        max_tokens=512,
        stream=stream,
    )

    if not stream:
        return response.choices[0].message.content

    for chunk in response:
        token = chunk.choices[0].delta.content
        if token:
            print(token, end="", flush=True)
    print()

if __name__ == "__main__":
    # Standard generation
    result = generate_text("Give me python code for hello world")
    print(result)

    # Streaming generation
    print("\n--- Streaming Output ---")
    generate_text("OUTPUT.", stream=True)
