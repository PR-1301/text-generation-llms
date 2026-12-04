from dotenv import load_dotenv
import os
import gradio as gr
from gradio.themes import Soft
from pydantic import SecretStr

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")
if not groq_key:
    raise RuntimeError("GROQ_API_KEY is not set. Add it to your environment or .env file.")

system_prompt = """
You are a helpful, knowledgeable assistant. Answer clearly and accurately,
using a tone and level of detail suited to the user's request. If you are unsure
or lack current information, be transparent about that.
"""

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=SecretStr(groq_key),
    temperature=0.5
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="history"),
    ("user", "{input}")
])

chain = prompt | llm | StrOutputParser()

print("How can i help you?")


def chat(user_input: str, hist: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
    print(user_input, hist)

    langchain_history: list[HumanMessage | AIMessage] = []
    for item in hist:
        if item["role"] == "user":
            langchain_history.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            langchain_history.append(AIMessage(content=item["content"]))

    response = chain.invoke({"input": user_input, "history": langchain_history})

    return "", hist + [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": response}
    ]


def clear_chat() -> tuple[str, list[dict[str, str]]]:
    return "", []


page = gr.Blocks(title="Chat with Tesla", fill_height=True, fill_width=True)

with page:
    gr.Markdown("""
    # \U0001F9E0 Chat Here!
    """)

    chatbot = gr.Chatbot(scale=1)

    msg = gr.Textbox(show_label=False, placeholder="Ask Anything...")
    msg.submit(chat, [msg, chatbot], [msg, chatbot])

    clear = gr.Button("Clear Chat", variant="secondary")
    clear.click(clear_chat, outputs=[msg, chatbot])

page.launch(theme=Soft())
