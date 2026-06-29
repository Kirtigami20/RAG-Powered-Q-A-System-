from groq import Groq
from dotenv import load_dotenv
from memory import get_previous_history
import os

# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# ==========================================
# CHECK WHETHER REWRITING IS REQUIRED
# ==========================================

def needs_query_rewrite(user_question: str) -> bool:

    question = user_question.lower().strip()

    # --------------------------------------
    # Pronouns requiring previous context
    # --------------------------------------

    pronouns = {

        "it",
        "its",
        "they",
        "them",
        "this",
        "that",
        "these",
        "those",
        "he",
        "she",
        "his",
        "her",
        "their"

    }

    words = question.split()

    for word in words:

        word = word.strip(".,?!")

        if word in pronouns:

            return True


    # --------------------------------------
    # Incomplete follow-up questions
    # --------------------------------------

    incomplete_patterns = [

        "why",
        "how",
        "what about",
        "what else",
        "what are the types",
        "types",
        "tell me more",
        "explain more",
        "more",
        "continue",
        "elaborate",
        "can you explain more",
        "give more details",
        "expand",
        "what next"

    ]

    for pattern in incomplete_patterns:

        if question == pattern:

            return True


    # --------------------------------------
    # Short follow-up questions
    # --------------------------------------

    if len(words) <= 3:

        first_word = words[0]

        if first_word in {

            "why",
            "how",
            "when",
            "where",
            "which"

        }:

            return True


    return False


# ==========================================
# QUERY REWRITER
# ==========================================

def rewrite_query(user_question: str):

    # Skip LLM rewrite if the question is already standalone
    if not needs_query_rewrite(user_question):
        print("\nQuery Rewrite: skipped (question is already standalone)")
        return user_question

    history = get_previous_history()

    if history.strip() == "":

        return user_question

    prompt = f"""
You are a Query Rewriting Assistant.

Your ONLY job is to convert ambiguous or incomplete follow-up questions into clear, standalone questions.

Rules:

1. Carefully read the Conversation History to identify the SUBJECT or TOPIC being discussed.

2. If the current question is vague, incomplete or refers implicitly to a topic from history, rewrite it as a complete standalone question using the correct subject from history.

3. Resolve explicit references like: it, its, they, them, this, that, these, those — replacing them with the actual subject from the conversation.

4. Also resolve implicit references where the user does not name the subject at all:
   Example:
   History:
   User: What is a Transformer?
   Assistant: The Transformer is a model architecture...
   Current Question: list the advantages
   Rewritten: List the advantages of the Transformer

5. If a new topic was introduced in the last user message, use that topic.
   If the current question clearly refers to the last answered topic, use that topic.

6. If the current question is already complete and standalone (does not depend on history), return it EXACTLY as it is.

7. Never add unnecessary context. Never answer the question.

8. Return ONLY the rewritten standalone question. No explanation, no preamble.

========================
Conversation History
========================

{history}

========================
Current Question
========================

{user_question}

Standalone Question:
"""

    response = client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[

            {

                "role": "user",

                "content": prompt

            }

        ]

    )

    rewritten = response.choices[0].message.content.strip()

    return rewritten