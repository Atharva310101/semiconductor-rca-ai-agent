import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter # <-- CORRECTED IMPORT
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic_settings import BaseSettings

# --- 1. Configuration and Settings ---
class Settings(BaseSettings):
    GOOGLE_API_KEY: str
    class Config:
        env_file = '.env'
settings = Settings()

KNOWLEDGE_BASE_DIR = 'knowledge_base'
VECTOR_DB_DIR = 'data/vectordb'

# --- 2. Ingestion Logic (One-time setup) ---
def ingest_knowledge_base():
    print("--- Starting Knowledge Base Ingestion ---")
    loader = DirectoryLoader(KNOWLEDGE_BASE_DIR, glob="**/*.md", loader_cls=TextLoader)
    documents = loader.load()
    if not documents:
        print("No documents found. Ingestion skipped.")
        return
    print(f"Loaded {len(documents)} documents.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=settings.GOOGLE_API_KEY)
    if not os.path.exists(VECTOR_DB_DIR):
        print(f"Creating new vector database at '{VECTOR_DB_DIR}'...")
        db = Chroma.from_documents(chunks, embeddings, persist_directory=VECTOR_DB_DIR)
        print("✅ Vector database created and documents ingested.")
    else:
        print("Vector database already exists. Ingestion skipped.")
    return

# --- 3. The Query Tool for the Agent ---
def query_knowledge_base(query: str) -> str:
    print(f"--- TOOL: Querying Knowledge Base with: '{query}' ---")
    if not os.path.exists(VECTOR_DB_DIR):
        return "Error: Knowledge base has not been ingested yet."
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=settings.GOOGLE_API_KEY)
    db = Chroma(persist_directory=VECTOR_DB_DIR, embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 2})
    try:
        relevant_docs = retriever.invoke(query)
    except Exception as e:
        return f"Error during knowledge base retrieval: {e}"
    if not relevant_docs:
        return "No relevant information found in the knowledge base."
    formatted_output = "--- Retrieved Knowledge Base Excerpts ---\n\n"
    for i, doc in enumerate(relevant_docs):
        formatted_output += f"Excerpt {i+1}:\n{doc.page_content}\n--------------------------------------\n"
    return formatted_output

# --- 4. Main execution block to run ingestion and test the query tool ---
if __name__ == '__main__':
    ingest_knowledge_base()
    print("\n--- Running Test for KnowledgeBaseTool ---")
    test_query = "What are the common causes of Edge-Ring defects?"
    query_result = query_knowledge_base(test_query)
    print("\n--- Tool Output ---")
    print(query_result)
    print("--------------------")