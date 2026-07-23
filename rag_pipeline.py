from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from opentelemetry import context
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv
import tempfile
import os

from typer import prompt

#Sample knowledge base content
KNOWLEDGE_BASE = """# LangChain Framework

LangChain is a framework for developing applications powered by language models. It was created by Harrison Chase in October 2022.

## Core Components

1. **Models**: LangChain supports various LLM providers including OpenAI, Anthropic, and local models.

2. **Prompts**: Templates for structuring inputs to language models.

3. **Chains**: Sequences of calls to models and other components.

4. **Agents**: Systems that use LLMs to determine which actions to take.

5. **Memory**: Components for persisting state between chain/agent calls.

## LangGraph

LangGraph is a library for building stateful, multi-actor applications. Key features:
- State management
- Cycles and loops
- Human-in-the-loop
- Persistence

## Pricing

LangChain itself is open source and free. LangSmith (the observability platform) has a free tier and paid plans starting at $39/month.

## Getting Started

Install with: pip install langchain langchain-openai
Create your first chain in under 10 lines of code.
"""

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
llm = ChatOpenAI(

    base_url="https://models.github.ai/inference",

    model="gpt-4o-mini",

    api_key=os.getenv("GITHUB_TOKEN"),

    temperature=0)

def test_llm():

    response = llm.invoke("Reply with exactly: LLM is working")

    print(response.content)

def create_kb():

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", " ", ""])
    doc = Document(
        page_content=KNOWLEDGE_BASE, metadata={"source": "langchain_knowledge_base.md"}
    )

    chunks= splitter.split_documents([doc])

    vector_store= Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=tempfile.mkdtemp()
    )
    return vector_store

def demo_basic_rag():
    vector_store = create_kb()

    retriever = vector_store.as_retriever( 
        search_type = "similarity",
        search_kwargs={"k": 2})
    
    #rag prompt template
    prompt_template = ChatPromptTemplate.from_template(
        """Use the following context to answer the question:{context}.
        questions: {question}
        If the answer is not contained within the context, say 'I don't know'.""")
    
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )

    # def run_rag(question: str):
    #  docs = retriever.invoke(question)

    #  context = format_docs(docs)

    #  inputs = {
    #     "context": context,
    #     "question": question,
    #  }

    #  messages = prompt_template.invoke(inputs)

    #  response = llm.invoke(messages)

    #  answer = StrOutputParser().invoke(response)

    #  return answer

    questions = [
        "What is LangChain?",
        "Who created LangChain?",
        "What is LangGraph used for?",
    ]

    print("Basic RAG Demo:")
    for q in questions:
        answer = rag_chain.invoke(q)
        print(f"Q: {q}\n A: {answer}\n")


if __name__ == "__main__":
    demo_basic_rag()
