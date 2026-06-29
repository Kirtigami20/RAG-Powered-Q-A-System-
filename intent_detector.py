"""
Intent Detector

Detects:
1. Greetings
2. Exit Commands

Everything else is forwarded to the RAG pipeline.
"""

# ==========================================
# GREETING KEYWORDS
# ==========================================

GREETINGS = [

    "hi",
    "hello",
    "hey",
    "hii",
    "good morning",
    "good afternoon",
    "good evening"

]


# ==========================================
# EXIT KEYWORDS
# ==========================================

EXIT_COMMANDS = [

    "quit",
    "exit",
    "bye"

]


# ==========================================
# INTENT DETECTOR
# ==========================================

def detect_intent(user_input: str):

    user_input = user_input.strip().lower()

    # -----------------------------
    # Greeting
    # -----------------------------

    if user_input in GREETINGS:

        return {

            "intent": "greeting",

            "response": "Hello! How can I help you today?"

        }

    # -----------------------------
    # Exit
    # -----------------------------

    if user_input in EXIT_COMMANDS:

        return {

            "intent": "exit",

            "response": None

        }

    # -----------------------------
    # Default -> RAG
    # -----------------------------

    return {

        "intent": "rag",

        "response": None

    }