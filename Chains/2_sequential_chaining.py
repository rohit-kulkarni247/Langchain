from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="meta-llama/llama-3-8b-instruct")

# First prompt: get facts
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a facts expert who knows facts about {sport}."),
        ("human", "Tell me {fact_count} facts.")
    ]
)

# Second prompt: translate
translation_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an expert in translating the given english language input into {language} language."),
        ("human", "Translate the following text to {language}: {text}")
    ]
)

# Build first chain (facts)
facts_chain = prompt_template | llm | StrOutputParser()

# Build translation chain (takes "text" + "language")
translation_chain = translation_template | llm | StrOutputParser()

# Input
inputs = {
    "sport": "Boxing",
    "fact_count": 2,
    "language": "Chinese"
}

# Run facts first
english_facts = facts_chain.invoke(inputs)
print("=== English Facts ===")
print(english_facts)
print()

# Run translation
translated = translation_chain.invoke({
    "text": english_facts,
    "language": inputs["language"]
})

print("=== Translated Facts ===")
print(translated)
