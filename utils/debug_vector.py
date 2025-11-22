# This script regenerates the feature vector for a single, known genuine profile.
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MinMaxScaler
import networkx as nx
from collections import defaultdict
import joblib
import re

# --- CONFIGURATION ---
# Choose the index of a known GENUINE profile from your original dataset
PROFILE_INDEX_TO_CHECK = 10 # Change this to any index with Label 0

# --- LOAD ORIGINAL DATA ---
try:
    df = pd.read_pickle("LinkedIn_Dataset.pcl")
    profile_to_check = df.loc[PROFILE_INDEX_TO_CHECK]
    scaler = joblib.load('numeric_scaler.pkl')
except FileNotFoundError as e:
    print(f"Error loading a required file: {e}")
    print("Please make sure 'LinkedIn_Dataset.pcl' and 'numeric_scaler.pkl' exist.")
    exit()


# --- RE-RUN THE ENTIRE FEATURE ENGINEERING PIPELINE ---

# 1. Full Cleaning function
def clean_text(text):
    if pd.isnull(text): return ""
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# 2. Feature Generation
# Numeric - This list MUST match the columns used to create numeric_scaler.pkl
numeric_columns_to_keep = [
    'Connections', 'Followers', # Added these back to match the scaler's memory
    'Number of Experiences', 'Number of Educations', 'Number of Skills',
    'Number of Licenses', 'Number of Volunteering', 'Number of Recommendations', 
    'Number of Projects', 'Number of Publications', 'Number of Courses', 
    'Number of Honors', 'Number of Scores', 'Number of Languages', 
    'Number of Organizations', 'Number of Interests', 'Number of Activities'
]
# Filter to columns that actually exist in the profile data
existing_numeric_cols = [col for col in numeric_columns_to_keep if col in profile_to_check]
numeric_features = pd.DataFrame([profile_to_check[existing_numeric_cols]])
numeric_scaled = scaler.transform(numeric_features)
numeric_df = pd.DataFrame(numeric_scaled, columns=existing_numeric_cols)

# Graph (will be 0 for a single profile, which is correct for debugging)
graph_df = pd.DataFrame([[0, 0]], columns=['degree_centrality', 'pagerank'])

# Text
text_columns = [
    'Full Name', 'Workplace', 'Location', 'About', 'Experiences', 'Educations', 'Skills',
    'Licenses', 'Volunteering', 'Recommendations', 'Projects', 'Publications', 'Courses',
    'Honors', 'Scores', 'Languages', 'Organizations', 'Interests', 'Activities'
]
# Clean text before combining
cleaned_texts = [clean_text(str(profile_to_check.get(col, ''))) for col in text_columns]
combined_text = ' '.join(cleaned_texts)

sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
embedding = sbert_model.encode([combined_text])
embedding_df = pd.DataFrame(embedding)

# 3. Assemble the final "ground truth" vector
# Ensure column names of embedding_df are strings to avoid concat issues
embedding_df.columns = [str(i) for i in embedding_df.columns]

ground_truth_vector = pd.concat([embedding_df, numeric_df, graph_df], axis=1)

print("--- GROUND TRUTH VECTOR (OFFLINE) ---")
print(ground_truth_vector)
ground_truth_vector.to_csv('ground_truth_vector.csv', index=False)
print("\nSaved to ground_truth_vector.csv")

