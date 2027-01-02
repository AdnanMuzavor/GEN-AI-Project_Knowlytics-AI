
"""
Test Hugging Face embedding generation.
"""

import logging

from knowlytics_ai.embeddings.embedding_model import (
    get_embedding_model,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two normalised vectors."""

    return sum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )

def main():

    embeddings = get_embedding_model()

    # Test sentences.
    sentences = [
        "How can I reset my password?",
        "What is the procedure to change my password?",
        "How do I prepare a chocolate cake?",
    ]

    print("\nGenerating document embeddings...")

    document_vectors = embeddings.embed_documents(sentences)

    print(f"Number of vectors: {len(document_vectors)}")

    for index, vector in enumerate(document_vectors, start=1):

        print(f"\nVector {index}")
        print(f"Dimensions: {len(vector)}")
        print(f"First 10 values: {vector[:10]}")

    # Test embedding a user query.
    query = "I want to change my account password."

    print("\nGenerating query embedding...")

    query_vector = embeddings.embed_query(query)

    print(f"Query: {query}")
    print(f"Query vector dimensions: {len(query_vector)}")
    print(f"First 10 values: {query_vector[:10]}")
    
    similarity_1 = cosine_similarity(
    document_vectors[0],
    document_vectors[1],
    )

    similarity_2 = cosine_similarity(
        document_vectors[0],
        document_vectors[2],
    )

    print("\nSEMANTIC SIMILARITY RESULTS")

    print(
        "Password reset vs Password change:",
        round(similarity_1, 4),
    )

    print(
        "Password reset vs Chocolate cake:",
        round(similarity_2, 4),
    )

if __name__ == "__main__":
    main()
