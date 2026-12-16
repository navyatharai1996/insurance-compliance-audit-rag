
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

# STEP 1: Define project paths

PROJECT_DIR = Path(__file__).resolve().parent

INPUT_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"

OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "embeddings.json"


# STEP 2: Load the processed chunks

chunks = []

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        chunks.append(json.loads(line))

print("Total chunks loaded:", len(chunks))


# STEP 3: Load the embedding model

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully.")


# STEP 4: Extract text from each chunk

texts = [chunk["text"] for chunk in chunks]


# STEP 5: Generate embeddings

embeddings = model.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("Embeddings generated successfully.")


# STEP 6: Attach embeddings to their original chunks

records = []

for chunk, embedding in zip(chunks, embeddings):

    records.append({
        "source": chunk["source"],
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "embedding": embedding.tolist()
    })


# STEP 7: Save embeddings to JSON

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(records, file, indent=2)


# STEP 8: Display results

print("\nEmbedding generation completed.")
print("Total records:", len(records))
print("Embedding dimensions:", len(embeddings[0]))
print("Saved to:", OUTPUT_FILE)
