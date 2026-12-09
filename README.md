# Movie Recommender (Streamlit)

A small content based recommender built for my M.S. AI coursework (AI and Human Computer Interaction). Pick a movie and it suggests the most similar titles from a 10 movie sample catalog.

## How it works

- Combines each movie's genre and short description into one text field.
- Turns that text into TF-IDF vectors (scikit-learn, English stop words removed).
- Ranks the other movies by cosine similarity to the one you picked.
- Streamlit gives a simple interface: choose a movie, choose how many results (1 to 5).

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limits

- The catalog is 10 hand written sample entries in movies.csv, so results are a demo of the method, not real recommendations.
- Content only: no user ratings or collaborative filtering, so it can't learn anyone's taste.
- Not evaluated against a held out set.

## Files

- app.py: the Streamlit app and recommender logic
- movies.csv: the sample catalog
- requirements.txt: pandas, scikit-learn, streamlit
