from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="meta-llama/llama-3-8b-instruct")

template = "Write a {tone} email to {company} expressing interest in the {position} position, mentioning {skill} as a key strength. Keep it to 4 lines max."

prompt_template = ChatPromptTemplate.from_template(template=template)

prompt = prompt_template.invoke({
    "tone": "energetic",
    "company": "Dell",
    "position": "senior software engineer",
    "skill": "java",
})
print(prompt)

result = llm.invoke(prompt)
print(result.content)

