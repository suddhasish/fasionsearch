# 🧠 Fashion Search AI — Comprehensive Documentation

## 📌 Project Overview

This project aims to build a **RAG-based intelligent product discovery system** for fashion products using the **Myntra dataset**. It combines retrieval-augmented generation (RAG), semantic embeddings, vector search, and a generative LLM layer to return personalized and meaningful fashion recommendations.

---

## ✅ Goals

- Improve product search through semantic understanding
- Integrate Retrieval-Augmented Generation (RAG)
- Provide explainable and conversational recommendations
- Deploy a lightweight application using Streamlit

---

## 📂 Data Source

- **Dataset**: [Myntra fashion dataset from Kaggle](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
- Fields used: `p_id`, `brand`, `name`, `price`, `description`

---

## 🛠️ Data Preprocessing

The dataset was preprocessed using `preprocess.py` with the following steps:

1. **Drop missing values** in essential fields: `brand`, `name`, `price`, and `description`
2. **Combine fields** into a single semantically rich `text` column:

```python
row['text'] = f"{row['brand']} {row['name']} costing Rs.{row['price']}. {row['description']}"
```

3. Exported to `data/myntra_cleaned.csv`

---

## 🏗️ System Architecture

### 1. Overall Design

```
+--------------+     +--------------------+     +---------------------+     +-----------------+
| User Query   | --> | Vector Search Layer| --> | LLM (OpenAI GPT-4)  | --> | Final Response   |
+--------------+     +--------------------+     +---------------------+     +-----------------+
```

### 2. Components

- **Embedding Layer**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector DB**: `ChromaDB` (DuckDB+Parquet based persistent store)
- **LLM**: `OpenAI GPT-4`
- **Frontend**: Streamlit app

---

## 📊 Embedding Layer

### ✔️ Embedding Strategy

- Model: `all-MiniLM-L6-v2` (384-d vector, efficient and accurate)
- Chunking Strategy: **Metadata-Aware Semantic Chunking**
  - Combines brand, name, price, and description into a single chunk
  - Ensures context preservation and higher semantic relevance

### ✔️ Implementation

```python
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(text_chunks)
```

### ✔️ Strengths

- Lightweight model suitable for fast vector generation
- Each chunk aligns to one product — ideal for fashion search

---

## 🔎 Search Layer

### ✔️ Vector Store

- `ChromaDB` with persistent DuckDB+Parquet storage
- Data ingested in batches (with chunk size limits)

```python
collection.add(
  documents=batch_texts,
  embeddings=batch_embeddings,
  ids=batch_ids
)
```

### ✔️ Cache Implementation

- Persistent collection stored in `chromadb_store/`
- Enables re-use without re-ingestion

### ✔️ Re-ranking (planned for future)

- Placeholder for integrating sentence-level re-rankers like `cross-encoder/ms-marco` (currently skipped for speed)

---

## 🧠 Generative Layer

### ✔️ Prompt Template

```python
You are a fashion expert. Based on the following product descriptions, suggest the best match for: "{query}"

{context_docs}

Answer:
```

### ✔️ Model

- `OpenAI GPT-4`
- Uses semantic context retrieved from ChromaDB to ground the response

### ✔️ Output

- A natural language fashion recommendation tailored to the user query

---

## 🔍 Query Search

### ✔️ Sample Queries

#### 1. Query: "Party wear dress for women"

- **Top Matches**: Sequined tops, velvet gowns
- **LLM Output**: "A shimmering sequined dress with an A-line silhouette would be perfect for parties."

#### 2. Query: "Winter jackets for men under 2000"

- **Top Matches**: Quilted jackets, puffer coats
- **LLM Output**: "Consider the polyester puffer jacket by Roadster, perfect for cold weather and priced at Rs.1899."

#### 3. Query: "Comfortable sandals for everyday use"

- **Top Matches**: Slip-on sandals, EVA soles
- **LLM Output**: "Try casual slip-on sandals by Puma with cushioned soles, ideal for all-day wear."

*(Screenshots available in ****\`\`**** folder)*

---

## 📄 Documentation

### ✔️ Design Choices

- Focused on **semantic search** and **LLM integration**
- Persistent ChromaDB setup for scalability
- Modular code split into:
  - `preprocess.py`
  - `ingest_to_chromadb.py`
  - `rag_pipeline.py`
  - `app.py`

### ✔️ Challenges Faced

- ChromaDB batch size limits → Fixed via chunked ingestion
- Deprecation warnings → Migrated to new client structure
- Embedding speed → Resolved using MiniLM for balance

### ✔️ Future Enhancements

- Add re-ranking (bi-encoder/cross-encoder)
- Add product image previews
- Search filtering via price/category

---

## 🖥️ How to Run the App

### Step 1: Preprocess Dataset

```bash
python scripts/preprocess.py
```

### Step 2: Ingest Data into ChromaDB

```bash
python scripts/ingest_to_chromadb.py
```

### Step 3: Run Streamlit App

```bash
streamlit run app.py
```

Ensure you have your `OPENAI_API_KEY` set in the environment:

```bash
export OPENAI_API_KEY=your_key_here
```

---

## ✅ Summary

This RAG-based Fashion Search AI application demonstrates an effective combination of retrieval and generation. The system is modular, extensible, and designed for real-world product discovery in the fashion domain.

> 🔍 **Key Strength**: Metadata-aware semantic chunking paired with vector search and LLM grounding.

