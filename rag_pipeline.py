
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

def filter_relevant_evidence(question, classified_evidence):

    relevant_evidence = {
        "controls": [],
        "audit_findings": [],
        "regulations": []
    }

    keywords = question.lower().split()

    for category, evidence_list in classified_evidence.items():

        for evidence in evidence_list:

            evidence_text = evidence["text"].lower()

            matching_keywords = [
                word for word in keywords
                if word in evidence_text
            ]

            if matching_keywords:
                relevant_evidence[category].append({
                    **evidence,
                    "matched_keywords": matching_keywords
                })

    return relevant_evidence


def generate_answer(question, relevant_evidence):

    control_evidence = []
    audit_evidence = []
    regulatory_evidence = []

    # Build control evidence
    for evidence in relevant_evidence["controls"]:

        control_text = f"""
Source: {evidence['source']}
Chunk ID: {evidence['chunk_id']}
Matched keywords: {evidence['matched_keywords']}

Content:
{evidence['text']}
"""
        control_evidence.append(control_text)

    # Build historical audit evidence
    for evidence in relevant_evidence["audit_findings"]:

        audit_text = f"""
Source: {evidence['source']}
Chunk ID: {evidence['chunk_id']}
Matched keywords: {evidence['matched_keywords']}

Content:
{evidence['text']}
"""
        audit_evidence.append(audit_text)

    # Build regulatory evidence
    for evidence in relevant_evidence["regulations"]:

        regulatory_text = f"""
Source: {evidence['source']}
Chunk ID: {evidence['chunk_id']}
Matched keywords: {evidence['matched_keywords']}

Content:
{evidence['text']}
"""
        regulatory_evidence.append(regulatory_text)

    # Prepare labelled evidence sections
    context = f"""
INTERNAL CONTROL EVIDENCE:
{''.join(control_evidence) if control_evidence else "No relevant control evidence found."}

HISTORICAL AUDIT FINDINGS:
{''.join(audit_evidence) if audit_evidence else "No relevant audit findings found."}

REGULATORY REQUIREMENTS:
{''.join(regulatory_evidence) if regulatory_evidence else "No relevant regulatory evidence found."}
"""

    prompt = f"""
You are an insurance compliance and audit research assistant.

Answer the user's question using ONLY the evidence provided below.

IMPORTANT RULES:

1. Treat internal controls, historical audit findings and
   regulatory requirements as separate evidence categories.

2. Only identify something as an internal control if it appears
   in the INTERNAL CONTROL EVIDENCE section.

3. Historical audit findings are not internal controls.

4. Do not invent relationships between evidence records.

5. Do not contradict the provided evidence.

6. Do not introduce facts that are not documented.

7. If information is unavailable, explicitly state that it
   is not available in the provided evidence.

8. Include source filenames and chunk IDs for factual claims.

9. Do not make final legal compliance or audit conclusions.

RETRIEVED AND FILTERED EVIDENCE:

{context}

USER QUESTION:

{question}

Structure your answer as:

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

def validate_answer(answer, relevant_evidence):

    validation_results = []

    # Combine all relevant evidence into one text block
    evidence_text = ""

    for category, evidence_list in relevant_evidence.items():

        for evidence in evidence_list:
            evidence_text += evidence["text"].lower() + "\n"

    # Check whether important source identifiers appear
    source_ids = [
        "ctrl-01",
        "ctrl-02",
        "ctrl-03",
        "ctrl-04",
        "ctrl-05",
        "ctrl-06",
        "aud-001",
        "aud-002",
        "aud-003",
        "aud-004"
    ]

    for source_id in source_ids:

        if source_id.upper() in answer.upper():

            if source_id in evidence_text:

                validation_results.append(
                    f"{source_id.upper()}: Source reference found in evidence."
                )

            else:

                validation_results.append(
                    f"{source_id.upper()}: WARNING - Source reference not found."
                )

    return validation_results

# --------------------------------
# 5. Run the complete RAG pipeline
# --------------------------------

question = input("\nEnter your insurance compliance question: ")

search_results = semantic_search(question)


# Classify retrieved evidence
classified_evidence = classify_evidence(search_results)

# Filter evidence based on question relevance
relevant_evidence = filter_relevant_evidence(
    question,
    classified_evidence
)

# Display filtered evidence
print("\nRELEVANCE FILTER RESULTS")

for category, evidence_list in relevant_evidence.items():

    print(f"\n{category.upper().replace('_', ' ')}")

    if not evidence_list:
        print("No relevant evidence found.")
        continue

    for evidence in evidence_list:
        print("Source:", evidence["source"])
        print("Chunk ID:", evidence["chunk_id"])
        print("Matched keywords:", evidence["matched_keywords"])
        print("Text:", evidence["text"])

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


# Generate answer using filtered evidence
answer = generate_answer(question, relevant_evidence)

print("\nGENERATED ANSWER")
print(answer)

# Validate source references in the generated answer
validation_results = validate_answer(
    answer,
    relevant_evidence
)

print("\nANSWER VALIDATION RESULTS")

if not validation_results:
    print("No control or audit source identifiers found in the answer.")

else:
    for result in validation_results:
        print(result)
