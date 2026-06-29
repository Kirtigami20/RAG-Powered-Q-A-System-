import sys
sys.stdout.reconfigure(encoding="utf-8")

from pypdf import PdfReader
from intent_detector import detect_intent
from faq_detector import detect_faq
from tool_detector import execute_tool
from tools import send_summary_email, send_conversation_email, is_valid_email
from memory import ( add_message, get_history, clear_history, conversation_history )
from chunker import chunk_sentence_grouped

from evaluation import (
    start_timer,
    stop_timer,
    generate_report
)

from vectorstore import (
    create_collection,
    add_documents
)

from retriever import rag_query

from guardrails import (
    input_guardrail,
    output_guardrail,
    topic_relevance_check
)

from hallucination_check import (
    check_answer_grounded,
    add_uncertainty_disclaimer
)


# ==========================================
# LOAD PDF
# ==========================================

def load_document(filepath: str):

    reader = PdfReader(filepath)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("Loading and Indexing Document...")
    print("=" * 60)

    # -----------------------------
    # Load PDF
    # -----------------------------

    pdf_path = "data/ai_docs.pdf"

    text = load_document(pdf_path)

    # -----------------------------
    # Chunking
    # -----------------------------

    chunks = chunk_sentence_grouped(text)

    print(f"Total Chunks: {len(chunks)}")

    # -----------------------------
    # Create ChromaDB Collection
    # -----------------------------

    collection = create_collection(
        "rag_store"
    )

    # -----------------------------
    # Store Chunks
    # -----------------------------

    add_documents(
        collection,
        chunks
    )

    print("Vector Database Ready.")

    print("\nRAG Chatbot Started")
    print("Type 'quit' to exit.\n")

    allowed_topics = [

        "transformer",
        "attention",
        "encoder",
        "decoder",
        "neural network"

    ]
    # Store the latest RAG answer/summary
    last_summary = ""
    waiting_for_email = False
    email_mode_chosen = False
    email_content_type = "summary"  # default

    while True:

        user_input = input("You : ").strip()

        # =====================================
        # WAITING FOR EMAIL
        # =====================================

        if waiting_for_email:

            # Step 1: Ask what to send (last answer or full chat)
            if not email_mode_chosen:

                choice = user_input.strip().lower()

                if choice == "back":
                    print("\nAssistant:")
                    print("Email cancelled.")
                    waiting_for_email = False
                    email_mode_chosen = False
                    continue

                if choice == "1":
                    email_content_type = "summary"
                    email_mode_chosen = True
                    print("\nAssistant:")
                    print("Please enter your email address (or type 'back' to cancel):")
                    continue

                elif choice == "2":
                    email_content_type = "conversation"
                    email_mode_chosen = True
                    print("\nAssistant:")
                    print("Please enter your email address (or type 'back' to cancel):")
                    continue

                else:
                    print("\nAssistant:")
                    print("Please enter 1 or 2, or type 'back' to cancel.")
                    continue

            # Step 2: Collect and validate email, retry on invalid
            email_input = user_input.strip()

            if email_input.lower() == "back":
                print("\nAssistant:")
                print("Email cancelled.")
                waiting_for_email = False
                email_mode_chosen = False
                continue

            if not is_valid_email(email_input):
                print("\nAssistant:")
                print("❌ Invalid email address. Please enter a valid email (e.g. name@example.com), or type 'back' to cancel:")
                continue

            # Step 3: Send email
            if email_content_type == "summary":
                success, message = send_summary_email(email_input, last_summary)
            else:
                success, message = send_conversation_email(email_input, list(conversation_history))

            print("\nAssistant:")
            if success:
                print(f"✅ {message}")
            else:
                print(f"❌ Failed to send: {message}")
                print("Please try again with a different email, or type 'back' to cancel:")
                continue

            waiting_for_email = False
            email_mode_chosen = False
            continue

        # Save user message to memory
        add_message("User", user_input)

        # =================================
        # INTENT DETECTION
        # =================================

        intent = detect_intent(user_input)

        if intent["intent"] == "greeting":

            print("\nAssistant:")
            print(intent["response"])
            add_message("Assistant", intent["response"])
            print("\n")

            continue



        faq = detect_faq(user_input)

        if faq["matched"]:

            print("\nAssistant:")
            print(faq["answer"])
            add_message("Assistant", faq["answer"])

            print(f"\nFAQ Similarity : {faq['score']:.2f}")

            continue

        if intent["intent"] == "exit":

            clear_history()

            break

        # =====================================
        # TOOL CALLING
        # =====================================

        tool_result = execute_tool(user_input)

        tool = tool_result.get("tool", "none")
        confidence = tool_result.get("confidence", 0.0)

        print(f"\nDetected Tool : {tool}")
        print(f"Confidence    : {confidence:.2f}")

        # Ignore uncertain predictions
        if confidence < 0.70:
            tool = "none"

        if tool == "send_email":

            if last_summary == "" and len(conversation_history) == 0:
                print("\nAssistant:")
                print("No conversation yet to email.")
                continue

            print("\nAssistant:")
            print("What would you like to email?")
            print("  1. Last answer only")
            print("  2. Full conversation history")
            print("  (Type 'back' to cancel)")

            waiting_for_email = True
            email_mode_chosen = False
            continue

        # =================================
        # INPUT GUARDRAIL
        # =================================

        is_safe, reason = input_guardrail(
            user_input
        )

        if not is_safe:

            print(f"\nBlocked : {reason}\n")

            continue

        # =================================
        # TOPIC CHECK
        # =================================

        if not topic_relevance_check(
            collection,
            user_input
        ):

            print(
                "\nQuestion is outside the document topics.\n"
            )

            continue



 
        # =================================
        # RAG QUERY
        # =================================


        start = start_timer()
        result = rag_query(
            collection,
            user_input
        )

        latency = stop_timer(start)

        answer = result["answer"]

        retrieved_chunks = result[
            "retrieved_chunks"
        ]

        # =================================
        # NO CONTEXT — Short-circuit path
        # =================================

        if not retrieved_chunks:
            print("\nAssistant:")
            print(answer)
            add_message("Assistant", answer)
            print()
            continue

        # =================================
        # HALLUCINATION CHECK
        # =================================

        hallucination_result = check_answer_grounded(

            answer,

            retrieved_chunks

        )

        final_answer = add_uncertainty_disclaimer(

            answer,

            hallucination_result

        )

        # =================================
        # OUTPUT GUARDRAIL
        # =================================

        is_safe_output, cleaned_answer = output_guardrail(

            final_answer

        )

        if not is_safe_output:

            print("\nResponse Blocked.\n")

            continue
        # Save the latest generated answer
        last_summary = cleaned_answer

        report = generate_report(

            user_input,

            cleaned_answer,

            retrieved_chunks,

            latency,

            hallucination_result

        )

        # =================================
        # PRINT RESULT
        # =================================

        print("\nAssistant:")
        print(cleaned_answer)

        add_message("Assistant", cleaned_answer)

        # Note: hallucination warning is already embedded inside cleaned_answer by add_uncertainty_disclaimer

        print()

        # =================================
        # PRINT EVALUATION REPORT
        # =================================

        print("=" * 60)
        print("Evaluation Report")
        print("=" * 60)

        for key, value in report.items():
            print(f"{key:<25} : {value}")

        print("=" * 60)
        print()

if __name__ == "__main__":

    main()