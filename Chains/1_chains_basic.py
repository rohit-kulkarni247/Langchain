from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="meta-llama/llama-3-8b-instruct")

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a facts expert who knows facts about {sport}."),
        ("human", "Tell me {fact_count} facts.")
    ]
)

chain = prompt_template | llm | StrOutputParser()

result = chain.invoke({
    "sport": "F1",
    "fact_count": 2
}) 
print(result)

