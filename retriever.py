from groq import Groq
from dotenv import load_dotenv
import os

from memory import get_previous_history
from query_rewriter import rewrite_query

from vectorstore import query_collection
from prompts import build_rag_prompt

# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# ==========================================
# RAG QUERY
# ==========================================
def rag_query(
    collection,
    user_question: str,
    llm_model: str = "llama-3.3-70b-versatile"
        ) -> dict:
    """
    Complete RAG Pipeline

    Steps:
    1. Retrieve relevant chunks
    2. Build prompt
    3. Send prompt to Groq
    4. Return answer + retrieved chunks
    """

    # -----------------------------
    # STEP 1 : Retrieve Documents
    # -----------------------------
    standalone_question = rewrite_query(
        user_question
    )

    print("\nRewritten Query:")
    print(standalone_question)

    retrieved_chunks = query_collection(

        collection,

        standalone_question,

        top_k=3
        )


    # -----------------------------
    # STEP 2 : Guard — no relevant chunks found
    # -----------------------------

    if not retrieved_chunks:
        return {
            "answer": "I could not find relevant information in the document for your question.",
            "retrieved_chunks": []
        }

    # -----------------------------
    # STEP 3 : Create Context
    # -----------------------------

    context = "\n\n".join(
        retrieved_chunks
    )


    # -----------------------------
    # STEP 4 : Build Prompt
    # -----------------------------

    # Use previous history only — excludes the current question to avoid duplication in the prompt
    history = get_previous_history()

    if history.strip() == "":
        history = "No previous conversation."

    prompt = build_rag_prompt(

    context,

    standalone_question,

    history

    )

    # -----------------------------
    # STEP 5 : Call Groq
    # -----------------------------

    response = client.chat.completions.create(

        model=llm_model,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    # -----------------------------
    # STEP 5 : Return Result
    # -----------------------------

    return {

        "answer": answer,

        "retrieved_chunks": retrieved_chunks

    }