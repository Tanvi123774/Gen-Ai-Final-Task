from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Defined globally to avoid reloading in every function
EMBEDDING_MODEL = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def create_vector_store(chunks, persist_dir):
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=EMBEDDING_MODEL,
        persist_directory=persist_dir
    )
    # Chroma handles persistence automatically in newer versions
    return vectorstore

def load_vector_store(persist_dir):
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=EMBEDDING_MODEL
    )