import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openrouter import ChatOpenRouter

from prompts import SYSTEM_PROMPT

# Load environment variables from .env file
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
model = os.getenv("LLM_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b:free"

llm = ChatOpenRouter(
    api_key=api_key,
    model=model,
    temperature=0,
)

if __name__ == "__main__":
    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content="HELLO!"),
    ])
    print(response.content)
