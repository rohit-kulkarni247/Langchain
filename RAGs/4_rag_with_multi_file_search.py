import os
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_dir = os.path.join(current_dir, "db", "multi_input_db")

embeddings = HuggingFaceEmbeddings(model_name="thenlper/gte-small")
db = Chroma(persist_directory=persistent_dir, embedding_function=embeddings)

while True:
    query = input("\nWhat do you want know about?\n")

    if(query == "exit"):
        break

    retriever = db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 4, "score_threshold": 0.7}
    )

    relevant_docs = retriever.invoke(query)

    combined_input = (
        "Here are some documents that might help answer the question: "
        + query
        + "\n\n Relevant Documents:\n"
        + "\n\n".join([doc.page_content for doc in relevant_docs])
        + "\n\n Please provide an answer based only on the provided documents. If the answer is not found or is not relevant, then respond with I'm not sure."
    )
    llm = ChatOpenAI(model="meta-llama/llama-3-8b-instruct")


    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input)
    ]

    result = llm.invoke(messages)

    print("---- Relevant Documents ----")
    print(result.content)