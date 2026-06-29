import time

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from hallucination_check import check_answer_grounded

# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# ANSWER RELEVANCE
# ==========================================

def evaluate_answer_relevance(
    question,
    answer
):

    question_embedding = embedding_model.encode(
        question
    ).reshape(1, -1)

    answer_embedding = embedding_model.encode(
        answer
    ).reshape(1, -1)

    similarity = cosine_similarity(

        question_embedding,

        answer_embedding

    )[0][0]

    return round(float(similarity), 3)


# ==========================================
# RETRIEVAL EVALUATION
# ==========================================

def evaluate_retrieval(
    retrieved_chunks
):

    total_chunks = len(retrieved_chunks)

    # No chunks retrieved — return 0 instead of dividing by zero
    if total_chunks == 0:
        return 0.0

    non_empty_chunks = sum(

        1

        for chunk in retrieved_chunks

        if chunk.strip()

    )

    retrieval_score = non_empty_chunks / total_chunks

    return round(retrieval_score, 3)


# ==========================================
# LATENCY
# ==========================================

def start_timer():

    return time.time()


def stop_timer(start_time):

    return round(

        time.time() - start_time,

        3

    )


# ==========================================
# COMPLETE REPORT
# ==========================================

def generate_report(

    question,

    answer,

    retrieved_chunks,

    latency,

    hallucination=None

):

    relevance_score = evaluate_answer_relevance(

        question,

        answer

    )

    retrieval_score = evaluate_retrieval(

        retrieved_chunks

    )

    if hallucination is None:

        hallucination = check_answer_grounded(

            answer,

            retrieved_chunks

        )

    report = {

        "Retrieval Score": retrieval_score,

        "Answer Relevance": relevance_score,

        "Overlap Score": hallucination["overlap_score"],

        "LLM Verdict": hallucination["llm_verdict"],

        "Likely Hallucination": hallucination["likely_hallucination"],

        "Latency (sec)": latency

    }

    return report