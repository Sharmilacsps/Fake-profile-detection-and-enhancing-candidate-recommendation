Fake Profile Detection & Enhanced Candidate Recommendation System

A multi-modal, explainable AI system designed to detect fake LinkedIn-style profiles (Human-written & GPT-generated) and provide high-quality candidate recommendations to HR managers.
The system integrates Machine Learning + Deep Learning + SBERT + ANN to ensure both security and efficiency in recruitment workflows.

Project Highlights

Detects Genuine, GPT-Generated-Genuine, Human-Written Fake, and GPT-Generated Fake profiles.
Uses a Hierarchical Two-Level XGBoost Classifier for classification.
Provides explainability through SHAP values for every prediction.
Recommends candidates using a high-speed SBERT + ANN (Annoy Index) engine.
Fully functional web application built using Flask.
Stores verified profiles in a dedicated database for safe recommendation.

System Architecture

1️)Fake Profile Detection Module
Level-1 Model (Authenticity Gate)
Predicts: Genuine (0) or Deceptive (1)

Level-2 Model (Deception Sorter)
Distinguishes between:
Human-Written Fake
GPT-Generated Fake

2️)Explainability Module (SHAP)
Shows the top features,
Explains why a profile was marked fake or genuine.

3️) Candidate Recommendation Module
Uses SBERT to create profile embeddings.
Uses ANN (Annoy Index) for ultra-fast nearest neighbour search.


SQLite (database.db) – stores user profiles

SQLite (verified_genuine_candidates.db) – stores AI-verified genuine candidates


 How to Run the Project
1. Clone the Repository
git clone https://github.com/Sharmilacsps/Fake-profile-detection-and-enhancing-candidate-recommendation.git
cd Fake-profile-detection-and-enhancing-candidate-recommendation

2. Create Virtual Environment
python -m venv venv
venv\Scripts\activate

3. Install Dependencies
pip install -r requirements.txt

4. Run the Flask App
python app.py
