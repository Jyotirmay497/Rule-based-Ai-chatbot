"""
Simple Recommendation System - Based on User Preferences
Demonstrates: user input, similarity matching, ranked recommendations
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. SMALL DATASET (movies with genre/tag tags as "features")
movies = [
    {"title": "Inception",        "tags": "sci-fi thriller mind-bending action dreams"},
    {"title": "The Notebook",     "tags": "romance drama emotional love story"},
    {"title": "The Dark Knight",  "tags": "action thriller superhero crime drama"},
    {"title": "La La Land",       "tags": "romance musical drama emotional"},
    {"title": "Interstellar",     "tags": "sci-fi drama space emotional thriller"},
    {"title": "3 Idiots",         "tags": "comedy drama friendship emotional bollywood"},
    {"title": "Dangal",           "tags": "sports drama inspiring bollywood emotional"},
    {"title": "John Wick",        "tags": "action thriller revenge fast-paced"},
    {"title": "The Hangover",     "tags": "comedy friendship chaotic funny"},
    {"title": "Zindagi Na Milegi Dobara", "tags": "friendship drama travel bollywood emotional"},
]

# 2. TAKE USER INPUT (interests/preferences)
def get_user_input():
    print("Tell me your interests (e.g. 'action thriller bollywood emotional')")
    user_input = input("Your preferences: ").strip()
    return user_input

# 3. MATCH PREFERENCES USING SIMILARITY (TF-IDF + cosine similarity)
def recommend(user_input, movies, top_n=3):
    all_tags = [m["tags"] for m in movies] + [user_input]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_tags)

    # last row = user's vector, rest = movies
    user_vector = tfidf_matrix[-1]
    movie_vectors = tfidf_matrix[:-1]

    similarities = cosine_similarity(user_vector, movie_vectors).flatten()

    # rank movies by similarity score
    ranked = sorted(
        zip(movies, similarities),
        key=lambda x: x[1],
        reverse=True
    )
    return ranked[:top_n]

# 4. DISPLAY RECOMMENDATIONS
def display_recommendations(ranked):
    print("\n=== Recommended For You ===")
    for i, (movie, score) in enumerate(ranked, 1):
        print(f"{i}. {movie['title']}  (match score: {score:.2f})")


if __name__ == "__main__":
    user_input = get_user_input()
    if not user_input:
        print("No input given, showing top overall picks instead.")
        user_input = "drama emotional"

    results = recommend(user_input, movies, top_n=3)
    display_recommendations(results)
    