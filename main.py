import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#Prepare the Data
movies = pd.read_csv(r'C:\Users\HusseinEl-Morsy\OneDrive - IBM\Desktop\ML\MovieRecommendationSystem\dataset.csv')

movies['tags'] = movies['genre'] + " " + movies['overview']

df = movies[['id', 'title', 'tags']]

#Build the vector
cv = CountVectorizer(max_features=10000, stop_words='english')

vec = cv.fit_transform(df['tags'].values.astype('U')).toarray()

#Find the Similarity
sim = cosine_similarity(vec)

def recommend(movie):
    idx = df[df['title'].str.lower() == movie.lower()].index[0]
    dist = sorted(list(enumerate(sim[idx])), reverse=True, key=lambda vec:vec[1])
    for i in dist[0:5]:
        print(movies.iloc[i[0]].title)

movie = input("Enter a movie name: ")
recommend(movie)



