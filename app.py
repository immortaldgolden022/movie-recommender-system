import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_resource
def load():
    new = pd.read_pickle("movie_list.pkl")
    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(new["tags"])
    return new, cosine_similarity(vectors)


new, similarity = load()


def recommend(movie):
    index = new[new["title"] == movie].index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return [new["title"][i[0]] for i in scores[1:6]]


st.title("Movie Recommender")
movie = st.selectbox("Pick a movie", new["title"])

if st.button("Recommend"):
    for name in recommend(movie):
        st.write(name)
