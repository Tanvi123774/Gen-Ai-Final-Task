from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from embedding_store import load_vector_store
from config import CHROMA_DIR, GOOGLE_API_KEY

def build_rag_chain():
    vectorstore = load_vector_store(CHROMA_DIR)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Updated model name to avoid 404
    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview", 
        google_api_key=GOOGLE_API_KEY,
        temperature=0
    )

    # Bridge between dictionary input and LLM string input
    template = """You are a helpful customer support assistant. 
    Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer based on the context, say you don't know.
    
    Context: {context}
    Question: {question}
    
    Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # The LCEL Chain
    rag_chain = (
        {
            "context": retriever | format_docs, 
            "question": RunnablePassthrough()
        }
        | prompt   # Formats the dict into a prompt for the LLM
        | llm 
        | StrOutputParser()
    )

    return rag_chain

    return rag_chain