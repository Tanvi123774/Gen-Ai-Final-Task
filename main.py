import os
from document_processor import load_and_split
from embedding_store import create_vector_store
from final_rag import build_rag_chain
from hitl_module import human_escalation
from config import PDF_PATH, CHROMA_DIR

def setup():
    if not os.path.exists(CHROMA_DIR):
        print("📄 Processing document...")
        chunks = load_and_split(PDF_PATH)

        print("🔍 Creating embeddings (this may take a minute on first run)...")
        create_vector_store(chunks, CHROMA_DIR)
        print("✅ Setup complete!\n")
    else:
        print("⚡ Vector DB found. Skipping indexing.\n")

def run():
    try:
        qa_chain = build_rag_chain()
        print("🚀 RAG System Ready!")
    except Exception as e:
        print(f"❌ Initialization Error: {e}")
        return

    while True:
        query = input("\n💬 Ask your question (or type 'exit'): ")

        if query.lower() == "exit":
            print("👋 Goodbye!")
            break

        if not query.strip():
            continue

        try:
            answer = qa_chain.invoke(query)
            print("\n🤖 Answer:\n", answer)

            # HITL Logic
            low_confidence_phrases = ["don't know", "not mentioned", "cannot find"]
            if (
                not answer 
                or any(phrase in answer.lower() for phrase in low_confidence_phrases)
                or len(answer.strip()) < 10
            ):
                escalation = human_escalation(query)
                print("\n👨‍💼", escalation)

        except Exception as e:
            print("\n❌ Runtime Error occurred:", str(e))

if __name__ == "__main__":
    setup()
    run()