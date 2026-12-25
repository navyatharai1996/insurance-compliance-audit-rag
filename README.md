# Insurance Compliance & Audit Intelligence — RAG Prototype

## 1. Project Overview

This project is a local Retrieval-Augmented Generation (RAG) prototype built with Python, Sentence Transformers and Ollama.

It retrieves relevant information from synthetic insurance documents covering:

- Regulatory requirements
- Internal controls
- Historical audit findings

Users can enter natural-language questions and receive answers generated using retrieved document evidence.

The purpose is to demonstrate how semantic search and a locally hosted Large Language Model (LLM) can support evidence retrieval and information analysis in an insurance compliance and audit context.

**This is an experimental prototype, not a production compliance or audit decision-making system.**

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application logic and RAG pipeline |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Converts text into 384-dimensional vectors |
| NumPy | Numerical operations and cosine similarity |
| Ollama | Local LLM runtime and API |
| Llama 3.2 3B | Generates answers from retrieved evidence |
| JSON / JSONL | Stores processed chunks and embeddings |

## 3. How It Works

The application follows these stages:

1. **Document ingestion:** Reads synthetic `.txt` and `.md` documents from the documents directory.
2. **Document chunking:** Splits documents into smaller sections. Structured control and audit documents are separated by their identifiers; regulatory documents use word-based chunking.
3. **Embedding generation:** Converts each text chunk into a 384-dimensional numerical vector using `all-MiniLM-L6-v2`.
4. **Semantic retrieval:** Converts the user's question into an embedding and compares it with stored document embeddings using cosine similarity.
5. **Evidence classification and filtering:** Groups retrieved records by document type and applies keyword-based relevance filtering.
6. **Answer generation:** Sends the question and selected evidence to the locally running Llama 3.2 3B model through the Ollama API.
7. **Basic output screening:** Checks whether cited source identifiers appear in the retrieved evidence and calculates lexical overlap between generated claims and evidence text.

## 4. Project Structure

```text
document_intelligence_assistant/
│
├── documents/
│   ├── historical_audit_findings.txt
│   ├── internal_controls.txt
│   └── regulatory_requirements.txt
│
├── data/
│   └── processed/
│       ├── chunks.jsonl
│       └── embeddings.json
│
├── app.py
├── generate_embeddings.py
├── semantic_search.py
├── rag_pipeline.py
├── ollama_test.py
├── Project Documentation.docx
└── README.md
```

## 5. Running the Project

### Prerequisites

- Python
- Required Python packages: `sentence-transformers` and `numpy`
- Ollama installed locally
- Llama 3.2 3B model downloaded through Ollama

### Step 1 — Activate the virtual environment

```powershell
.\doc_intelligence\Scripts\Activate.ps1
```

### Step 2 — Process the source documents

```powershell
python app.py
```

This reads the source documents, creates text chunks and saves them in the processed data directory.

### Step 3 — Generate embeddings

```powershell
python generate_embeddings.py
```

This generates and stores embeddings for the processed document chunks.

### Step 4 — Run the RAG pipeline

Ensure Ollama is running locally and the `llama3.2:3b` model is available.

```powershell
python rag_pipeline.py
```

Enter a question when prompted.

## 6. Limitations and Responsible Use

This prototype has several limitations:

- The source documents contain synthetic training data, not actual regulatory or company documents.
- Keyword filtering can exclude relevant evidence or retain irrelevant matches.
- Semantic similarity indicates textual relevance, not factual correctness.
- The LLM can misinterpret controls or generate unsupported statements.
- Source identifier checks confirm that a reference appears in retrieved evidence; they do not verify the accuracy of the associated claim.
- Lexical overlap screening measures shared vocabulary, not factual entailment. A high score does not establish that a claim is correct.
- Human review is required before using any retrieved information in an actual compliance or audit assessment.

The system must not be used to make final legal, regulatory, compliance or audit decisions.

## 7. Future Improvements

Potential future enhancements include:

- Improved semantic and hybrid retrieval.
- More robust claim-to-evidence verification.
- Structured mapping between regulatory obligations and internal controls.
- Better identification of potential control coverage gaps.
- A user interface for searching and reviewing evidence.
- More comprehensive evaluation using test questions and expected evidence.

## 8. Project Objective

The project demonstrates practical implementation of a local RAG architecture, including document processing, embedding generation, semantic retrieval, API integration with a local LLM, and basic evidence screening.
