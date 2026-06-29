# 📚 RAG PDF Chatbot with Memory, Tool Calling & Evaluation

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from PDF documents using semantic search and Large Language Models (LLMs). The project includes conversation memory, query rewriting, FAQ detection, guardrails, hallucination detection, evaluation metrics, and an LLM-based tool-calling system for emailing responses.

---

## 🚀 Features

- 📄 PDF-based Question Answering
- ✂️ Fixed-size Document Chunking
- 🧠 SentenceTransformer Embeddings (all-MiniLM-L6-v2)
- 🗄️ ChromaDB Vector Database
- 🔍 Semantic Retrieval
- 💬 Conversation Memory
- 🔄 Query Rewriting for Follow-up Questions
- 🤖 Groq Llama-3.3-70B Answer Generation
- 📌 FAQ Detection using Embeddings
- 👋 Rule-based Greeting & Exit Intent Detection
- 🛠️ LLM-based Tool Detection
- 📧 Email Tool (Send Last Answer)
- 🛡️ Input & Output Guardrails
- 🚫 Hallucination Detection
- 📊 RAG Evaluation Metrics

---

## 🏗️ Project Architecture

```
                 User
                   │
                   ▼
          Intent Detector
                   │
                   ▼
            FAQ Detector
                   │
                   ▼
        LLM Tool Detector
         │              │
         │              ▼
         │         Email Tool
         │
         ▼
     Input Guardrail
         │
         ▼
   Topic Relevance Check
         │
         ▼
    Query Rewriting
         │
         ▼
      ChromaDB Search
         │
         ▼
   Retrieved Chunks
         │
         ▼
     Prompt Builder
         │
         ▼
       Groq LLM
         │
         ▼
 Hallucination Check
         │
         ▼
  Output Guardrail
         │
         ▼
 Evaluation Report
```

---

## 📂 Project Structure

```
rag-chatbot/
│
├── main.py
├── retriever.py
├── vectorstore.py
├── chunker.py
├── prompts.py
├── query_rewriter.py
├── memory.py
├── tool_detector.py
├── tools.py
├── faq_detector.py
├── intent_detector.py
├── hallucination_check.py
├── evaluation.py
├── guardrails.py
├── data/
│   └── ai_docs.pdf
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

### Programming Language

- Python

### LLM

- Groq API
- Llama 3.3 70B Versatile

### Embedding Model

- all-MiniLM-L6-v2

### Vector Database

- ChromaDB

### Libraries

- Sentence Transformers
- Scikit-learn
- PyPDF
- python-dotenv
- smtplib
- email
- NumPy

---

## 🔄 Workflow

### 1. Load PDF

- Read PDF
- Extract text

### 2. Chunking

Split the document into fixed-size chunks.

### 3. Embedding Generation

Generate embeddings using:

```
all-MiniLM-L6-v2
```

### 4. Store in ChromaDB

Store document chunks and embeddings for semantic retrieval.

### 5. User Query

The chatbot receives the user's question.

### 6. Intent Detection

Handles greetings and exit commands.

### 7. FAQ Detection

Uses embedding similarity to answer common questions without calling the LLM.

### 8. Tool Detection

An LLM decides whether the Email Tool should be executed.

### 9. Query Rewriting

Converts follow-up questions into standalone questions using conversation history.

Example:

```
User: What is Transformer?

User: What are its types?

↓

Rewritten:

What are the types of the Transformer architecture?
```

### 10. Retrieval

Retrieve the most relevant chunks from ChromaDB.

### 11. Answer Generation

Generate the final response using Groq Llama.

### 12. Hallucination Detection

Checks whether the generated answer is supported by the retrieved context.

### 13. Output Guardrail

Ensures the final answer is safe before displaying it.

### 14. Evaluation

Displays:

- Retrieval Score
- Answer Relevance
- Hallucination Score
- Latency

---

## 🧠 Conversation Memory

The chatbot maintains conversation history to understand follow-up questions.

Example:

```
User:
What is Transformer?

User:
Explain its encoder.
```

The memory module allows the chatbot to understand that "its" refers to the Transformer.

---

## 🛠️ Tool Calling

The chatbot includes an LLM-based tool detector.

Current Tool:

- 📧 Send Last Answer via Email

Example:

```
User:
Email this answer.

↓

LLM detects:

send_email

↓

Email Tool executes.
```

---

## 📊 Evaluation Metrics

The chatbot reports:

| Metric | Description |
|----------|-------------|
| Retrieval Score | Retrieved chunk availability |
| Answer Relevance | Cosine similarity between question and answer |
| Hallucination Check | Grounding verification |
| Latency | Total response time |

---

## 🔐 Guardrails

### Input Guardrail

- Blocks unsafe queries
- Prevents prompt injection

### Output Guardrail

- Validates generated responses before displaying them

---

## 📧 Email Integration

Supports sending the latest generated answer to a user-provided email address using Gmail SMTP.

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/rag-chatbot.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Add your environment variables

```
GROQ_API_KEY=YOUR_GROQ_KEY

EMAIL_ID=YOUR_EMAIL

EMAIL_PASSWORD=YOUR_APP_PASSWORD
```

Run

```bash
python main.py
```

---

## 🔮 Future Improvements

- Local LLM integration using Ollama
- RAGAS Evaluation
- Hybrid Search (BM25 + Vector Search)
- Multiple Tool Support
- Conversation Summarization
- Streaming Responses

---

## 👨‍💻 Author

**Buddy**

B.Tech Information Technology

Built as a learning project to understand Retrieval-Augmented Generation, Vector Databases, Semantic Search, Prompt Engineering, Tool Calling, Guardrails, and LLM-based applications.
