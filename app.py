
from pathlib import Path
import json


# 1. Define the project folder
PROJECT_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = PROJECT_DIR / "documents"

# 2. Define the document types we can read
supported_files = [".txt", ".md"]

# 3. Create a list to store documents
documents = []

# 4. Read all supported documents
for file_path in DOCUMENTS_DIR.rglob("*"):

    if file_path.is_file() and file_path.suffix.lower() in supported_files:

        content = file_path.read_text(encoding="utf-8")

        if content.strip():

            documents.append({
                "filename": file_path.name,
                "content": content
            })

# 5. Display the results
print("\nINSURANCE COMPLIANCE & AUDIT INTELLIGENCE")
print("=" * 45)

print("Total documents loaded:", len(documents))

for document in documents:

    print("\nDocument:", document["filename"])
    print("Total characters:", len(document["content"]))
    print("Total words:", len(document["content"].split()))

print("\nDocument ingestion completed.\n")


# STEP 2: TEXT CHUNKING

CHUNK_SIZE = 120
CHUNK_OVERLAP = 20

all_chunks = []

for document in documents:
    words = document["content"].split()
    start = 0
    chunk_number = 1

    while start < len(words):
        end = start + CHUNK_SIZE
        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        all_chunks.append({
            "source": document["filename"],
            "chunk_id": f"{document['filename']}_chunk_{chunk_number}",
            "text": chunk_text
        })

        if end >= len(words):
            break

        start += CHUNK_SIZE - CHUNK_OVERLAP
        chunk_number += 1


# Save chunks as a JSON Lines file

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "chunks.jsonl"

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    for chunk in all_chunks:

        file.write(json.dumps(chunk) + "\n")


print("\nTEXT CHUNKING COMPLETED")
print("Total chunks created:", len(all_chunks))
print("Saved to:", OUTPUT_FILE)
