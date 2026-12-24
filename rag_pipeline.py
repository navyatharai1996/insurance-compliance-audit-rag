
import json
import numpy as np
import urllib.request

from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------
# 1. Load existing document embeddings
# --------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "data" / "processed" / "embeddings.json"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    records = json.load(file)

print("Total document records loaded:", len(records))


# --------------------------------
# 2. Load the embedding model
# --------------------------------

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# --------------------------------
# 3. Semantic search function
# --------------------------------

def semantic_search(question, top_k=3):

    query_embedding = embedding_model.encode(
        question,
        convert_to_numpy=True
    )

    scores = []

    for record in records:

        document_embedding = np.array(record["embedding"])

        similarity = np.dot(query_embedding, document_embedding) / (
            np.linalg.norm(query_embedding) *
            np.linalg.norm(document_embedding)
        )

        scores.append((similarity, record))

    scores.sort(key=lambda x: x[0], reverse=True)

    return scores[:top_k]


# --------------------------------
# 4. Generate answer using Ollama
# --------------------------------

def classify_evidence(search_results):

    classified_evidence = {
        "controls": [],
        "audit_findings": [],
        "regulations": []
    }

    for score, record in search_results:

        source = record["source"]

        if source == "internal_controls.txt":
            category = "controls"

        elif source == "historical_audit_findings.txt":
            category = "audit_findings"

        elif source == "regulatory_requirements.txt":
            category = "regulations"

        else:
            continue

        classified_evidence[category].append({
            "source": source,
            "chunk_id": record["chunk_id"],
            "similarity": round(float(score), 4),
            "text": record["text"]
        })

    return classified_evidence


def generate_answer(question, search_results):

    control_evidence = []
    audit_evidence = []
    regulatory_evidence = []

    # Classify retrieved evidence by source document
    for rank, (score, record) in enumerate(search_results, start=1):

        evidence = f"""
Evidence rank: {rank}
Similarity score: {score:.4f}
Source: {record['source']}
Chunk ID: {record['chunk_id']}

Content:
{record['text']}
"""

        if record["source"] == "internal_controls.txt":
            control_evidence.append(evidence)

        elif record["source"] == "historical_audit_findings.txt":
            audit_evidence.append(evidence)

        elif record["source"] == "regulatory_requirements.txt":
            regulatory_evidence.append(evidence)

    # Prepare clearly labelled evidence sections
    context = f"""
INTERNAL CONTROL EVIDENCE:
{''.join(control_evidence) if control_evidence else "No control evidence retrieved."}

HISTORICAL AUDIT FINDINGS:
{''.join(audit_evidence) if audit_evidence else "No audit findings retrieved."}

REGULATORY REQUIREMENTS:
{''.join(regulatory_evidence) if regulatory_evidence else "No regulatory evidence retrieved."}
"""

    prompt = f"""
You are an insurance compliance and audit research assistant.

Answer the user's question using only the retrieved evidence.

IMPORTANT RULES:

1. Treat internal control descriptions, audit findings and regulatory
   requirements as three different evidence categories.

2. Only identify something as an internal control if it appears in
   the INTERNAL CONTROL EVIDENCE section.

3. An audit finding is historical evidence, NOT an internal control.

4. Do not invent relationships between controls, audit findings
   and regulatory requirements.

5. Do not contradict explicit evidence.

6. Distinguish documented facts from potential gaps.

7. If information is unavailable, explicitly state that it is
   not available in the retrieved evidence.

8. Include source filenames and chunk IDs for factual claims.

9. Do not make final legal compliance or audit conclusions.

RETRIEVED EVIDENCE:

{context}

USER QUESTION:

{question}

Provide your answer using this structure:

1. Relevant internal controls
2. Supporting historical audit findings
3. Evidence limitations

EVIDENCE-BASED ANSWER:
"""

    url = "http://localhost:11434/api/generate"

    payload = {
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

    return result["response"]



# --------------------------------
# 5. Run the complete RAG pipeline
# --------------------------------

question = input("\nEnter your insurance compliance question: ")

search_results = semantic_search(question)


# Classify retrieved evidence
classified_evidence = classify_evidence(search_results)

# Display independently verified evidence categories
print("\nEVIDENCE CLASSIFICATION")

for category, evidence_list in classified_evidence.items():

    print(f"\n{category.upper().replace('_', ' ')}")

    if not evidence_list:
        print("No evidence retrieved.")
        continue

    for evidence in evidence_list:
        print("Source:", evidence["source"])
        print("Chunk ID:", evidence["chunk_id"])
        print("Similarity:", evidence["similarity"])
        print("Text:", evidence["text"])

print("\nRETRIEVED EVIDENCE")

for rank, (score, record) in enumerate(search_results, start=1):

    print(f"\nResult {rank}")
    print("Similarity:", round(float(score), 4))
    print("Source:", record["source"])
    print("Chunk ID:", record["chunk_id"])
    print("Retrieved text:")
    print(record["text"])

answer = generate_answer(question, search_results)

print("\nGENERATED ANSWER")
print(answer)
