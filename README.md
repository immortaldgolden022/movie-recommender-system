# Movie Recommender System

Pick a movie and get 5 similar ones.

**Live app:** YOUR_LINK_HERE

## How it works
1. Combines each movie's overview, genres, keywords, top 3 actors and director into one text
2. Cleans the text with stemming
3. Converts it to word counts (CountVectorizer, 5,000 words)
4. Compares movies using cosine similarity

**Data:** TMDB 5000 Movie Dataset (4,806 rows after cleaning)
**Tools:** Python, pandas, scikit-learn, NLTK, Streamlit
