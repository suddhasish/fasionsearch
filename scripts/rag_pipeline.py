import os
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import chromadb
from chromadb.config import Settings

# Setup persistent ChromaDB client
PERSIST_DIR = "chromadb_store"
client = chromadb.PersistentClient(path=PERSIST_DIR)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB collection
collection = client.get_collection("fashion_products")

# Setup OpenAI client
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def fashion_query(query, top_k=3):
    # Embed the query
    query_embedding = model.encode([query])[0]

    # Perform vector search
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    documents = results.get("documents", [[]])[0]

    if not documents:
        return [], "No matching products found."

    # Build prompt for LLM
    context_docs = "\n\n".join(documents)

    prompt = f"""You are a fashion expert. Based on the following product descriptions, suggest the best match for: "{query}"

{context_docs}

Answer:"""

    # Get response from OpenAI LLM
    response = openai_client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )

    return documents, response.choices[0].message.content.strip()
