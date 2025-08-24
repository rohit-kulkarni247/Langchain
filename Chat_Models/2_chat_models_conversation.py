from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

messages = [
    SystemMessage("You are an expert in the sport of cricket"),
    HumanMessage("Give a short summary of best cricket players and their achievements")
]

llm = ChatOpenAI(model="meta-llama/llama-3-8b-instruct")

result = llm.invoke(messages)

print(result.content)