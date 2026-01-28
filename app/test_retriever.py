import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_PATH = "chroma_db/"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embedding_function():
    print(f"Initializing embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    return embeddings


def load_vectorstore():
    embeddings = get_embedding_function()
    
    if not os.path.exists(CHROMA_PATH) or not os.listdir(CHROMA_PATH):
        print("ChromaDB not found! Run main.py first to create the vector store.")
        return None
    
    print("Loading ChromaDB vector store...")
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    print(f"Loaded vector store with {vectorstore._collection.count()} documents.")
    return vectorstore


def test_retriever(vectorstore, query, k=5):
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}")
    
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    
    docs = retriever.invoke(query)
    
    # [
    #     Document(
    #         page_content="To change the oil, first remove the plug...", 
    #         metadata={'source': 'manual.pdf', 'page': 45}
    #     ),
    #     Document(
    #         page_content="Ensure the oil filter is tightened...", 
    #         metadata={'source': 'manual.pdf', 'page': 46}
    #     )
    # ]
    print(f"\nFound {len(docs)} relevant chunks:\n")
    
    for i, doc in enumerate(docs, 1):
        print(f"{'─'*60}")
        print(f"CHUNK {i}")
        print(f"{'─'*60}")
        
        if doc.metadata:
            print(f"Source: {doc.metadata.get('source', 'Unknown')}")
            print(f"Page: {doc.metadata.get('page', 'N/A')}")
        
        print(f"\nContent ({len(doc.page_content)} chars):")
        print(f"{'─'*40}")
        print(doc.page_content)
        print()
    
    return docs


def test_similarity_with_scores(vectorstore, query, k=5):
    print(f"\n{'='*60}")
    print(f"SIMILARITY SEARCH WITH SCORES")
    print(f"QUERY: {query}")
    print(f"{'='*60}")
    
    results = vectorstore.similarity_search_with_score(query, k=k)
    
    print(f"\nFound {len(results)} relevant chunks:\n")
    
    for i, (doc, score) in enumerate(results, 1):
        print(f"{'─'*60}")
        print(f"CHUNK {i} | Score: {score:.4f} (lower = more similar)")
        print(f"{'─'*60}")
        
        if doc.metadata:
            print(f"Source: {doc.metadata.get('source', 'Unknown')}")
            print(f"Page: {doc.metadata.get('page', 'N/A')}")
        
        content_preview = doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content
        print(f"\nContent Preview:")
        print(f"{'─'*40}")
        print(content_preview)
        print()
    
    return results


def interactive_test():
    vectorstore = load_vectorstore()
    if not vectorstore:
        return
    
    print("\n" + "="*60)
    print("RETRIEVER TEST MODE")
    print("="*60)
    print("Commands:")
    print("  - Type a question to test the retriever")
    print("  - 'scores' + question: Show similarity scores")
    print("  - 'k=N' + question: Change number of chunks (e.g., 'k=10 what is love?')")
    print("  - 'quit' to exit")
    print("="*60)
    
    k = 5
    
    while True:
        query = input("\nEnter query: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query:
            print("Please enter a query.")
            continue
        
        if query.lower().startswith('k='):
            parts = query.split(' ', 1)
            try:
                k = int(parts[0].split('=')[1])
                query = parts[1] if len(parts) > 1 else ""
                print(f"Set k={k}")
                if not query:
                    continue
            except (ValueError, IndexError):
                print("Invalid k value. Use format: k=10 your question")
                continue
        
        if query.lower().startswith('scores '):
            query = query[7:]
            test_similarity_with_scores(vectorstore, query, k=k)
        else:
            test_retriever(vectorstore, query, k=k)


if __name__ == "__main__":
    interactive_test()
