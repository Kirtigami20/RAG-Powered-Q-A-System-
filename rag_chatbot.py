from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import chromadb
import os


# ====================================
# LOAD ENV
# ====================================

load_dotenv()

client_groq = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# ====================================
# PDF EXTRACTION
# ====================================

def extract_text_from_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# ====================================
# CHUNKING
# ====================================

def chunk_fixed_size(
    text,
    chunk_size=500,
    overlap=100
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ====================================
# LOAD PDF
# ====================================

print("Loading PDF...")

pdf_path = "data/ai_docs.pdf"

text = extract_text_from_pdf(pdf_path)

chunks = chunk_fixed_size(text)

print(f"Total Chunks: {len(chunks)}")


# ====================================
# EMBEDDING MODEL
# ====================================

print("Loading Embedding Model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ====================================
# CHROMADB
# ====================================

print("Creating Vector Store...")

client_db = chromadb.Client()

collection = client_db.get_or_create_collection(
    name="transformer_paper"
)


# ====================================
# STORE CHUNKS
# ====================================

existing = collection.count()

if existing == 0:

    print("Generating embeddings...")

    for i, chunk in enumerate(chunks):

        embedding = embedding_model.encode(
            chunk
        ).tolist()

        collection.add(
            ids=[str(i)],
            documents=[chunk],
            embeddings=[embedding]
        )

    print("Vector DB Ready!")

else:

    print("Vector DB already exists.")


# ====================================
# CHAT LOOP
# ====================================

print("\nRAG Chatbot Ready!")
print("Type 'exit' to stop.\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        break

    # --------------------------
    # EMBED QUESTION
    # --------------------------

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    # --------------------------
    # RETRIEVE TOP 3
    # --------------------------

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    retrieved_chunks = results["documents"][0]

    context = "\n\n".join(
        retrieved_chunks
    )

    # --------------------------
    # PROMPT
    # --------------------------

    prompt = f"""
You are a helpful assistant.

Answer ONLY using the provided context.

If the answer is not available in the context,
say:

"I could not find the answer in the provided context."

CONTEXT:
{context}

QUESTION:
{query}
"""

    # --------------------------
    # GROQ
    # --------------------------

    response = client_groq.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    print("\nAssistant:")
    print(answer)
    print()