import chromadb
from chromadb.config import Settings

# Use the same path as in ingestion
PERSIST_DIR = "chromadb_store"

# Setup persistent client
client = chromadb.PersistentClient(path=PERSIST_DIR)

# Access collection
collection = client.get_collection("fashion_products")

# View some data
results = collection.peek(5)  # Get 5 sample entries

for i, doc in enumerate(results["documents"]):
    print(f"\n🔹 Document {i+1}:")
    print(doc)
