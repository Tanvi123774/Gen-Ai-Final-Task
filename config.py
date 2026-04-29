import os
from dotenv import load_dotenv

load_dotenv()

# Use the exact variable name from your .env
GOOGLE_API_KEY = os.getenv("API_KEY")

PDF_PATH = "Customer Support pdf.pdf"
CHROMA_DIR = "./chroma_db"

# Safety check for file existence
if not os.path.exists(PDF_PATH):
    print(f"⚠️ Warning: {PDF_PATH} not found in current directory.")