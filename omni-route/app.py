import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="groq/openai/gpt-oss-120b",
    openai_api_key=os.getenv("API_KEY"),
    base_url="http://localhost:20128/v1",
)

result = llm.invoke("Explain GenAI")
print(result.content)