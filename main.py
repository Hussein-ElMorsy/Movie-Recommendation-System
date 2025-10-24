import pandas as pd
import numpy as np

movies = pd.read_csv(r'C:\Users\HusseinEl-Morsy\OneDrive - IBM\Desktop\ML\MovieRecommendationSystem\dataset.csv')

movies['tags'] = movies['genre'] + " " + movies['overview']


df = movies[['id', 'title', 'tags']]
print(df.head())
