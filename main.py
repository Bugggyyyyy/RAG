from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from fastapi import FastAPI
import faiss
import numpy as np

# -------------------------------
# 1) LOAD PDF
# -------------------------------
def load_pdf(path):
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"

    return text


# -------------------------------
# 2) CHUNK TEXT
# -------------------------------
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -------------------------------
# 3) PREPARE DOCUMENT
# -------------------------------
print("Loading PDF...")
text = load_pdf("sample.pdf")

print("Chunking document...")
chunks = chunk_text(text)

print(f"Created {len(chunks)} chunks")


# -------------------------------
# 4) CREATE EMBEDDINGS
# -------------------------------
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")
embeddings = embedding_model.encode(chunks)

embeddings = np.array(embeddings).astype("float32")


# -------------------------------
# 5) STORE IN FAISS
# -------------------------------
print("Building FAISS index...")
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print(f"Stored {index.ntotal} vectors in FAISS")


# -------------------------------
# 6) SEARCH FUNCTION
# -------------------------------
def search(query, k=3):
    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, k)

    results = [chunks[i] for i in indices[0]]
    return results


# -------------------------------
# 7) LOAD LLM
# -------------------------------
print("Loading FLAN-T5 model...")
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model_llm = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

print("LLM loaded successfully")


# -------------------------------
# 8) GENERATE ANSWER
# -------------------------------
def generate_answer(query):
    retrieved_chunks = search(query)
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
Answer the question using ONLY the context below.
If the answer is not present, say:
I could not find that in the document.

Context:
{context}

Question:
{query}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    outputs = model_llm.generate(
        **inputs,
        max_new_tokens=120
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer


# -------------------------------
# 9) FASTAPI
# -------------------------------
app = FastAPI()


@app.post("/query")
def query_api(data: dict):
    question = data["question"]
    answer = generate_answer(question)

    return {
        "question": question,
        "answer": answer
    }


# -------------------------------
# 10) LOCAL TEST
# -------------------------------
if __name__ == "__main__":
    query = "What is this document about?"

    print("\n===== QUERY =====")
    print(query)

    print("\n===== RETRIEVED CHUNKS =====")
    results = search(query)

    for i, chunk in enumerate(results, 1):
        print(f"\n--- Chunk {i} ---")
        print(chunk[:500])

    print("\n===== GENERATED ANSWER =====")
    answer = generate_answer(query)
    print(answer)