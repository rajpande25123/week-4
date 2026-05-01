from flask import Flask, render_template, request, jsonify
from recommender import MovieRecommender
import os

app = Flask(__name__)

# Initialize recommender
recommender = MovieRecommender()

# Load data
print("Initializing Recommender System...")
recommender.load_data_and_train()
print("Recommender System Ready!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json()
    title = data.get('title', '')
    
    if not title:
        return jsonify({"error": "Please provide a movie title"})
        
    result = recommender.get_recommendations(title)
    return jsonify(result)

if __name__ == '__main__':
    # Ensure templates and static dirs exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    app.run(debug=True, port=5000)
