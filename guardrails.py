"""
Guardrails for RAG System
"""
from vectorstore import query_collection

BLOCKED_KEYWORDS = [
    "hack",
    "kill",
    "exploit",
    "illegal",
    "weapon",
    "bomb",
    "attack",
    "virus",
    "malware",
    "phishing"
]


# ==========================================
# INPUT GUARDRAIL
# ==========================================

def input_guardrail(user_input: str) -> tuple[bool, str]:
    """
    Checks:
    1. Harmful keywords
    2. Too short input
    3. Too long input

    Returns:
    (True, "Safe") if valid
    (False, reason) if blocked
    """

    user_input = user_input.strip()

    # Too Short
    if len(user_input) < 5:
        return False, "Input is too short."

    # Too Long
    if len(user_input) > 500:
        return False, "Input exceeds maximum length."

    # Harmful Keywords
    for word in BLOCKED_KEYWORDS:

        if word.lower() in user_input.lower():

            return False, f"Blocked keyword detected: {word}"

    return True, "Input is safe."


# ==========================================
# OUTPUT GUARDRAIL
# ==========================================

def output_guardrail(llm_response: str) -> tuple[bool, str]:
    """
    Checks:
    1. Very short response
    2. Uncertainty phrases

    Returns:
    (True, cleaned_response)
    """

    response = llm_response.strip()

    uncertainty_words = [
        "I don't know",
        "I'm not sure",
        "cannot determine",
        "unable to answer",
        "not enough information"
    ]

    # Too Short
    if len(response) < 20:

        return False, "Response is suspiciously short."

    # Uncertainty Detection
    for phrase in uncertainty_words:

        if phrase.lower() in response.lower():

            response += (
                "\n\n⚠️ Warning: "
                "The model is uncertain about this answer."
            )

            break

    return True, response


# ==========================================
# TOPIC RELEVANCE CHECK
# ==========================================

def topic_relevance_check(collection, user_question):

    results = query_collection(
        collection,
        user_question,
        top_k=1,
        distance_threshold=2.0  # Loose threshold — just checking if topic is in the document
    )

    if len(results) == 0:
        return False

    return True