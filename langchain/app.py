from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

from settings import GEMINI_API_KEY
from tools import get_weather

def get_response(city):
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GEMINI_API_KEY,
    )

    agent = create_agent(
        model=model,
        tools=[get_weather],
        system_prompt="You are a helpful assistant."
    )
    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": f"What's the weather in {city}?"
            }
        ]
    })
    print(result["messages"][-1].content)

def main():
    city = input("Enter the city name : ")
    get_response(city)

if __name__ == "__main__":
    main()