from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda, RunnableParallel
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="meta-llama/llama-3-8b-instruct")

summary_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a movie critic."),
        ("human", "Provide a brief summary of the movie {movie}.")
    ]
)

def analyse_plot(plot):
    plot_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a movie critic."),
            ("human", "Analyse the plot: {plot}. What are its strengths and weaknesses?")
        ]
    )
    return plot_template.format_prompt(plot=plot)

def analyse_characters(characters):
    plot_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a movie critic."),
            ("human", "Analyse the characters: {characters}. What are its strengths and weaknesses?")
        ]
    )
    return plot_template.format_prompt(characters=characters)

def combine_verdicts(plot_analysis, character_analysis):
    return f"Plot analysis:- {plot_analysis}, Character Analysis:- {character_analysis}"

plot_branch_chain = (
    RunnableLambda(lambda x: analyse_plot(x)) | llm | StrOutputParser()
)

character_branch_chain = (
    RunnableLambda(lambda x: analyse_characters(x)) | llm | StrOutputParser()
)

chain = (
    summary_template | llm | StrOutputParser() |
    RunnableParallel(branches={"plot": plot_branch_chain, "characters": character_branch_chain}) |
    RunnableLambda(lambda x: combine_verdicts(x["branches"]["plot"], x["branches"]["characters"]))
)

result = chain.invoke({"movie": "Interstellar"})

print(result)