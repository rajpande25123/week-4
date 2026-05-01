import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

class MovieRecommender:
    def __init__(self, data_path='data/ml-latest-small'):
        self.movies_path = os.path.join(data_path, 'movies.csv')
        self.movies_df = None
        self.cosine_sim = None
        self.indices = None
        self.is_ready = False

    def load_data_and_train(self):
        if not os.path.exists(self.movies_path):
            print("Dataset not found!")
            return False

        # Load movies
        self.movies_df = pd.read_csv(self.movies_path)
        
        # Clean genres: replace '|' with spaces
        self.movies_df['genres'] = self.movies_df['genres'].str.replace('|', ' ', regex=False)
        
        # TF-IDF on genres
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(self.movies_df['genres'])
        
        # Compute Cosine Similarity
        self.cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        # Create a reverse map of indices and movie titles
        # Convert titles to lowercase for better matching
        self.movies_df['title_lower'] = self.movies_df['title'].str.lower()
        self.indices = pd.Series(self.movies_df.index, index=self.movies_df['title_lower']).drop_duplicates()
        
        self.is_ready = True
        return True

    def get_recommendations(self, title, top_n=5):
        if not self.is_ready:
            return {"error": "Model not trained"}
            
        title_lower = title.lower()
        
        # Check if title exists
        if title_lower not in self.indices:
            # Try to find a partial match
            matches = self.movies_df[self.movies_df['title_lower'].str.contains(title_lower, na=False)]
            if matches.empty:
                return {"error": "Movie not found"}
            # Use the first match
            idx = matches.index[0]
            matched_title = matches.iloc[0]['title']
        else:
            idx = self.indices[title_lower]
            matched_title = self.movies_df.iloc[idx]['title']
            
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]

        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort based on similarity scores
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get the scores of the top_n most similar movies
        # skip the first one since it's the movie itself
        sim_scores = sim_scores[1:top_n+1]
        
        # Get movie indices
        movie_indices = [i[0] for i in sim_scores]
        
        # Return the top_n most similar movies
        recommendations = self.movies_df.iloc[movie_indices][['title', 'genres']].to_dict('records')
        
        return {
            "query": matched_title,
            "recommendations": recommendations
        }
