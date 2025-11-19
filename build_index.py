import os
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
# ----------------------------------------
# CONFIGURATION
# ----------------------------------------
PDF_PATHS = {
    "employee": r"C:\Users\PC\Downloads\Empolyee_Chatbot_Main.pdf",
    "employer": r"C:\Users\PC\Downloads\Employer_ChatBot_Main.pdf"
}

FAISS_DIR = "faiss_index"
MODEL_NAME = "multi-qa-mpnet-base-dot-v1"

# ----------------------------------------
# LOAD PDF AND SPLIT INTO CHUNKS
# ----------------------------------------
def load_and_split(pdf_path):
    print(f"📄 Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    print(f"✂️ Split {len(chunks)} chunks from {os.path.basename(pdf_path)}")
    return chunks

# ----------------------------------------
# CREATE EMBEDDINGS
# ----------------------------------------
def create_embeddings():
    print(f"[🔤] Loading embedding model: {MODEL_NAME}")
    return HuggingFaceEmbeddings(model_name=MODEL_NAME)

# ----------------------------------------
# BUILD FAISS INDEX
# ----------------------------------------
def build_faiss_for_user(user_type: str, pdf_path: str):
    print(f"\n🚀 Building FAISS index for: {user_type}")
    chunks = load_and_split(pdf_path)
    embeddings = create_embeddings()

    vectorstore = FAISS.from_documents(chunks, embeddings)
    save_path = os.path.join(FAISS_DIR, f"{user_type}_index")
    os.makedirs(save_path, exist_ok=True)

    vectorstore.save_local(save_path)
    print(f"✅ {user_type.capitalize()} FAISS index saved at: {save_path}")

# ----------------------------------------
# MAIN FUNCTION
# ----------------------------------------
def main():
    os.makedirs(FAISS_DIR, exist_ok=True)
    
    for user_type, pdf_path in PDF_PATHS.items():
        if not os.path.exists(pdf_path):
            print(f"❌ File not found: {pdf_path}")
            continue
        build_faiss_for_user(user_type, pdf_path)

    print("\n🎉 All FAISS indexes built successfully!")

# ----------------------------------------
if __name__ == "__main__":
    main()
