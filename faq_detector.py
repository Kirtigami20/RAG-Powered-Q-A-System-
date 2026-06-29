from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# FAQ DATABASE
# ==========================================

FAQS = [

    {
        "question": "Who are you?",
        "answer": "I am a RAG chatbot that answers questions using the uploaded document."
    },

    {
        "question": "What can you do?",
        "answer": "I can answer questions using the uploaded PDF."
    },

    {
        "question": "How are you?",
        "answer": "I'm doing great! How can I help you today?"
    },

    {
        "question": "Thank you",
        "answer": "You're welcome!"
    },

    {
        "question": "Thanks",
        "answer": "Happy to help!"
    },

    {
        "question": "Bye",
        "answer": "Goodbye! Have a great day."
    },

    {
        "question": "good morning",
        "answer": "Good morning, how can i help you today?"
    },

    {
        "question": "good afternoon",
        "answer": "Good afternoon, how can i help you today?"
    },

    {
        "question": "good evening",
        "answer": "Good evening, how can i help you today?"
    },

    {
        "question": "good night",
        "answer": "Good night, have a great day"
    },


]


# ==========================================
# PRECOMPUTE FAQ EMBEDDINGS
# ==========================================

faq_questions = [
    faq["question"]
    for faq in FAQS
]

faq_embeddings = embedding_model.encode(
    faq_questions
)


# ==========================================
# FAQ DETECTOR
# ==========================================

def detect_faq(
    user_question,
    threshold=0.75
):

    query_embedding = embedding_model.encode(
        user_question
    )

    similarities = cosine_similarity(
        [query_embedding],
        faq_embeddings
    )[0]

    best_index = np.argmax(
        similarities
    )

    best_score = similarities[
        best_index
    ]

    if best_score >= threshold:

        return {

            "matched": True,

            "question": FAQS[best_index]["question"],

            "answer": FAQS[best_index]["answer"],

            "score": float(best_score)

        }

    return {

        "matched": False,

        "score": float(best_score)

    } 