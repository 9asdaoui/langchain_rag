import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


DATA_PATH = "data/"
CHROMA_PATH = "chroma_db/"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200



def load_documents():
    print("Loading PDF documents...")
    loader = PyPDFDirectoryLoader(DATA_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from PDFs.")
    return documents


def split_documents(documents):
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks


def get_embedding_function():
    print(f"Initializing embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    return embeddings


def create_or_load_vectorstore(chunks=None, force_recreate=False):
    embeddings = get_embedding_function()
    
    db_exists = os.path.exists(CHROMA_PATH) and os.listdir(CHROMA_PATH)
    
    if db_exists and not force_recreate:
        print("Loading existing ChromaDB vector store...")
        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings
        )
        print(f"Loaded vector store with {vectorstore._collection.count()} documents.")
    else:
        if chunks is None:
            documents = load_documents()
            chunks = split_documents(documents)
        
        print("Creating new ChromaDB vector store...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_PATH
        )
        print(f"Created vector store with {len(chunks)} documents.")
    
    return vectorstore


def create_retriever(vectorstore, k=5):
    print(f"Creating retriever (fetching top {k} relevant chunks)...")
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    return retriever

# ===================================================================================================

def get_prompt_template():
    template = """You are a helpful assistant that answers questions based ONLY on the provided context. 
If the answer is not found in the context, say "I don't have enough information in the provided documents to answer this question."

Context from documents:
{context}

Question: {question}

Answer based solely on the context above:"""
    
    return ChatPromptTemplate.from_template(template)


def format_docs(docs):
    return "\n\n---\n\n".join([doc.page_content for doc in docs])


def create_llm():
    print(f"Connecting to Ollama LLM ({LLM_MODEL}) at {OLLAMA_HOST}...")
    llm = OllamaLLM(
        model=LLM_MODEL,
        base_url=OLLAMA_HOST,
        temperature=0.3,
    )
    return llm


def create_rag_chain(retriever, llm):
    prompt = get_prompt_template()
    
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


def initialize_rag_system(force_recreate_db=False):
    print("\n" + "="*50)
    print("INITIALIZING RAG SYSTEM")
    print("="*50 + "\n")
    
    if force_recreate_db or not os.path.exists(CHROMA_PATH) or not os.listdir(CHROMA_PATH):
        documents = load_documents()
        chunks = split_documents(documents)
    else:
        chunks = None
    
    vectorstore = create_or_load_vectorstore(chunks, force_recreate_db)
    
    retriever = create_retriever(vectorstore)
    
    llm = create_llm()
    rag_chain = create_rag_chain(retriever, llm)
    
    print("\n" + "="*50)
    print("RAG SYSTEM READY!")
    print("="*50 + "\n")
    
    return rag_chain, vectorstore


def chat(rag_chain):
    print("Starting chat (type 'quit' to exit)...\n")
    
    while True:
        question = input("\n Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not question:
            print("Please enter a question.")
            continue
        
        print("\n Searching documents and generating answer...")
        try:
            answer = rag_chain.invoke(question)
            print(f"\n Answer:\n{answer}")
        except Exception as e:
            print(f"\n Error: {e}")


def query(rag_chain, question):
    """Single query function for programmatic use."""
    return rag_chain.invoke(question)



if __name__ == "__main__":

    rag_chain, vectorstore = initialize_rag_system(force_recreate_db=False)
    
    chat(rag_chain)