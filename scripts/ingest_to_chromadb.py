import os
import uuid
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# 📁 Setup persistent storage directory
PERSIST_DIR = "chromadb_store"

print("📁 Initializing ChromaDB with persistent storage...")
client = chromadb.PersistentClient(path=PERSIST_DIR)

# 📄 Load the cleaned Myntra dataset
print("📄 Loading preprocessed dataset...")
df = pd.read_csv("data/myntra_cleaned.csv")

# ✅ Safety check for required columns
if "text" not in df.columns or "p_id" not in df.columns:
    raise ValueError("❌ Required columns 'p_id' and 'text' are missing from myntra_cleaned.csv")

# 🚿 Drop rows with missing text field
print("🚿 Dropping rows with missing text...")
df = df.dropna(subset=["text"]).reset_index(drop=True)

# 🧠 Load sentence embedding model
print("🧠 Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 📦 Get or create Chroma collection
print("📦 Getting or creating Chroma collection...")
collection_name = "fashion_products"
if collection_name not in [col.name for col in client.list_collections()]:
    collection = client.create_collection(name=collection_name)
else:
    collection = client.get_collection(name=collection_name)

# 🔁 Batch ingestion
texts = df["text"].tolist()
ids = [str(uuid.uuid4()) for _ in texts]
BATCH_SIZE = 1000

print("🚀 Starting batch ingestion...")
for i in range(0, len(texts), BATCH_SIZE):
    batch_texts = texts[i:i+BATCH_SIZE]
    batch_ids = ids[i:i+BATCH_SIZE]
    print(f"🔄 Ingesting batch {i//BATCH_SIZE + 1} of {len(texts)//BATCH_SIZE + 1}...")
    batch_embeddings = model.encode(batch_texts).tolist()

    collection.add(
        documents=batch_texts,
        embeddings=batch_embeddings,
        ids=batch_ids
    )

print(f"✅ Successfully ingested {len(texts)} documents into ChromaDB.")