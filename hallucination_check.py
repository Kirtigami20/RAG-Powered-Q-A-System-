from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# =====================================
# Keyword Overlap
# =====================================

def keyword_overlap(answer, retrieved_chunks):

    context = " ".join(retrieved_chunks).lower()

    answer_words = set(answer.lower().split())

    context_words = set(context.split())

    overlap = answer_words.intersection(context_words)

    if len(answer_words) == 0:
        return 0

    score = len(overlap) / len(answer_words)

    return round(score, 2)


# =====================================
# Refusal Detection
# =====================================

def is_refusal(answer: str) -> bool:
    answer_clean = answer.strip().lower()
    
    refusal_phrases = [
        "i could not find the answer in the provided context",
        "this chatbot only answers questions related to the uploaded document",
        "i don't know",
        "i do not know",
        "i'm not sure",
        "cannot determine",
        "unable to answer",
        "not enough information",
        "not mentioned in the context",
        "not provided in the context",
        "does not contain this information",
        "not present in the retrieved context"
    ]
    
    for phrase in refusal_phrases:
        if phrase in answer_clean:
            return True
            
    return False


# =====================================
# Hallucination Check
# =====================================

def check_answer_grounded(
    answer,
    retrieved_chunks
):

    if is_refusal(answer):
        return {
            "overlap_score": 1.0,
            "llm_verdict": "YES",
            "llm_explanation": "Refusal response for missing information, not a hallucination.",
            "likely_hallucination": False
        }

    overlap_score = keyword_overlap(
        answer,
        retrieved_chunks
    )

    context = "\n".join(
        retrieved_chunks
    )

    prompt = f"""
Context:

{context}

Answer:

{answer}

Is the answer completely supported
by the context?

Reply only:

YES
or

NO

Then explain why.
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

    verdict = response.choices[0].message.content

    if "YES" in verdict.upper():
        llm_verdict = "YES"
    else:
        llm_verdict = "NO"

    return {

        "overlap_score": overlap_score,

        "llm_verdict": llm_verdict,

        "llm_explanation": verdict,

        "likely_hallucination":
        overlap_score < 0.4
        and
        llm_verdict == "NO"
    }


# =====================================
# Disclaimer
# =====================================

def add_uncertainty_disclaimer(
    answer,
    hallucination_result
):

    if hallucination_result[
        "likely_hallucination"
    ]:

        answer += (

            "\n\n⚠️ Warning: "

            "This answer may not be fully "

            "supported by the retrieved context."
        )

    return answer