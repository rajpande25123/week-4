import os
import requests
import zipfile
import io

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
TARGET_DIR = "data"

def download_and_extract_movielens():
    print(f"Downloading MovieLens dataset from {DATASET_URL}...")
    response = requests.get(DATASET_URL)
    
    if response.status_code == 200:
        print("Download successful. Extracting...")
        if not os.path.exists(TARGET_DIR):
            os.makedirs(TARGET_DIR)
            
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            z.extractall(TARGET_DIR)
        
        print("Extraction complete. Dataset is ready in the 'data/ml-latest-small' directory.")
    else:
        print(f"Failed to download dataset. Status code: {response.status_code}")

if __name__ == "__main__":
    download_and_extract_movielens()
