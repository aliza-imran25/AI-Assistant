import os
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings # Updated import
from langchain_community.vectorstores import FAISS

# Global variable to cache the vectorstore
_vectorstore = None

def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        if not os.path.exists("jd.txt"):
            # Create a dummy file or handle error if jd.txt is missing
            with open("jd.txt", "w") as f: f.write("Sample Job Description")
            
        with open("jd.txt", "r", encoding="utf-8") as f:
            text = f.read()

        splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_text(text)

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        _vectorstore = FAISS.from_texts(chunks, embeddings)
    return _vectorstore

def get_context(query):
    vs = get_vectorstore()
    # Fixed typo: as_retriever instead of as_retreiver
    retriever = vs.as_retriever()
    docs = retriever.invoke(query) # Use invoke instead of get_relevant_documents
    return "\n".join([doc.page_content for doc in docs])