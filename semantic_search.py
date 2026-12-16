
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# STEP 1: Define project paths

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "data" / "processed" / "embeddings.json"


# STEP 2: Load stored embeddings

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    records = json.load(file)

print("Total records loaded:", len(records))


# STEP 3: Load the same embedding model

model = SentenceTransformer("all-MiniLM-L6-v2")


# STEP 4: Define the search function

def semantic_search(question, top_k=3):

    # Convert the question into an embedding
    query_embedding = model.encode(
        question,
        convert_to_numpy=True
    )

    # Calculate cosine similarity
    scores = []

    for record in records:

        document_embedding = np.array(record["embedding"])

        similarity = np.dot(query_embedding, document_embedding) / (
            np.linalg.norm(query_embedding) *
            np.linalg.norm(document_embedding)
        )

        scores.append((similarity, record))

    # Sort results by similarity score
    scores.sort(key=lambda x: x[0], reverse=True)

    # Return the top matching chunks
    return scores[:top_k]


# STEP 5: Ask a question

question = input("\nEnter your question: ")

results = semantic_search(question)


# STEP 6: Display search results

print("\nSEARCH RESULTS")

for rank, (score, record) in enumerate(results, start=1):

    print(f"\nResult {rank}")
    print("Similarity score:", round(float(score), 4))
    print("Source:", record["source"])
    print("Chunk ID:", record["chunk_id"])
    print("Text:", record["text"])
