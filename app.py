import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Movie Recommendation System", layout="centered")

st.title("AI Movie Recommendation System")
st.write("This application recommends movies based on genre and description similarity.")

movies = pd.read_csv("movies.csv")

movies["combined_features"] = movies["genre"] + " " + movies["description"]

vectorizer = TfidfVectorizer(stop_words="english")
feature_matrix = vectorizer.fit_transform(movies["combined_features"])

similarity_matrix = cosine_similarity(feature_matrix)

selected_movie = st.selectbox("Choose a movie:", movies["title"])

number_of_recommendations = st.slider("Number of recommendations:", 1, 5, 3)

def recommend_movies(movie_title, number):
    movie_index = movies[movies["title"] == movie_title].index[0]
    similarity_scores = list(enumerate(similarity_matrix[movie_index]))
    sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    recommended_indexes = [i[0] for i in sorted_scores[1:number + 1]]
    return movies.iloc[recommended_indexes][["title", "genre", "description"]]

if st.button("Get Recommendations"):
    recommendations = recommend_movies(selected_movie, number_of_recommendations)
    st.subheader("Recommended Movies")
    for _, row in recommendations.iterrows():
        st.write(f"{row['title']}")
        st.write(f"Genre: {row['genre']}")
        st.write(row["description"])
        st.write("")