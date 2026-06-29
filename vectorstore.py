import chromadb
from sentence_transformers import SentenceTransformer


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# CREATE CHROMADB CLIENT
# ==========================================

client = chromadb.Client()


# ==========================================
# CREATE / GET COLLECTION
# ==========================================

def create_collection(collection_name: str):

    collection = client.get_or_create_collection(
        name=collection_name
    )

    return collection


# ==========================================
# ADD DOCUMENTS TO VECTOR DATABASE
# ==========================================

def add_documents(collection, chunks):

    # Prevent duplicate insertion
    if collection.count() > 0:

        print("Documents already exist in the collection.")

        return

    ids = []
    embeddings = []

    for i, chunk in enumerate(chunks):

        embedding = embedding_model.encode(
            chunk
        ).tolist()

        ids.append(str(i))
        embeddings.append(embedding)

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )

    print(f"{len(chunks)} chunks stored successfully!")


# ==========================================
# QUERY VECTOR DATABASE
# ==========================================

def query_collection(
    collection,
    query,
    top_k=3,
    distance_threshold=1.5
):
    """
    Query the vector store and return only chunks within the relevance threshold.
    Lower distance = more similar. Chunks with distance > threshold are discarded.
    """

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "distances"]
    )

    documents = results["documents"][0]
    distances = results["distances"][0]

    # Keep only chunks that are close enough to the query
    filtered_chunks = [
        doc for doc, dist in zip(documents, distances)
        if dist <= distance_threshold
    ]

    dist_str = ", ".join(f"{d:.3f}" for d in distances)
    print(f"\nRetrieval : {len(filtered_chunks)}/{len(documents)} chunks passed threshold (≤{distance_threshold}) | distances: [{dist_str}]")

    return filtered_chunks
