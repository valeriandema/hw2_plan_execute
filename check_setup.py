"""Перевірка оточення перед роботою. Запуск: python check_setup.py"""

import os
import sqlite3

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command, interrupt

load_dotenv()

conn = sqlite3.connect(":memory:")
saver = SqliteSaver(conn)
print("SqliteSaver: OK")

# стандартний ембедер ChromaDB погано шукає українською, тому беремо OpenAI
embedding_fn = OpenAIEmbeddingFunction(
    api_key_env_var="OPENAI_API_KEY",
    model_name="text-embedding-3-large",
)
client = chromadb.Client()
collection = client.create_collection(
    "test_collection",
    embedding_function=embedding_fn,
)
collection.add(
    documents=[
        "LangGraph - це фреймворк для агентів",
        "ChromaDB - vector database",
    ],
    ids=["doc1", "doc2"],
)
results = collection.query(query_texts=["агентний фреймворк"], n_results=1)
print(f"ChromaDB query: {results['documents'][0]}")

print(f"interrupt: OK ({interrupt.__name__}, {Command.__name__})")

llm = ChatOpenAI(model=os.environ["LLM_MODEL"])
response = llm.invoke("Привітайся трьома словами")
print(f"LLM ({os.environ['LLM_MODEL']}): {response.content}")
