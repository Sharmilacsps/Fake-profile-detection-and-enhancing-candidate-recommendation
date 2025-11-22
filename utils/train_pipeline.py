import os
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
import re
import networkx as nx
from collections import defaultdict, Counter
from typing import Tuple, Dict, List

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import xgboost as xgb
import shap


TEXT_COLUMNS = [
    'Full Name', 'Workplace', 'Location', 'About', 'Experiences', 'Educations',
    'Licenses', 'Volunteering', 'Skills', 'Recommendations', 'Projects',
    'Publications', 'Courses', 'Honors', 'Scores', 'Languages', 'Organizations',
    'Interests', 'Activities'
]

NUMERIC_COLUMNS = [
    'Connections', 'Followers', 'Number of Experiences', 'Number of Educations',
    'Number of Licenses', 'Number of Volunteering', 'Number of Skills',
    'Number of Recommendations', 'Number of Projects', 'Number of Publications',
    'Number of Courses', 'Number of Honors', 'Number of Scores',
    'Number of Languages', 'Number of Organizations', 'Number of Interests',
    'Number of Activities'
]


def clean_text(text: str) -> str:
    if pd.isnull(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_primary(value: str) -> str:
    if not value:
        return ""
    return str(value).split('\n')[0].strip()


def split_skills(skills_blob: str) -> List[str]:
    if not skills_blob:
        return []
    items = re.split(r"[\n,|;/]", str(skills_blob))
    return [s.strip().lower() for s in items if s.strip()]


def build_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    # Heterogeneous graph: profile nodes; edges via shared workplace, school, and skill co-occurrence
    G = nx.Graph()

    workplace_map: Dict[str, List[int]] = defaultdict(list)
    education_map: Dict[str, List[int]] = defaultdict(list)
    skill_map: Dict[str, List[int]] = defaultdict(list)

    for idx, row in df.iterrows():
        primary_workplace = extract_primary(row.get('Workplace', ''))
        if primary_workplace:
            workplace_map[primary_workplace].append(idx)

        primary_education = extract_primary(row.get('Educations', ''))
        if primary_education:
            education_map[primary_education].append(idx)

        for skill in split_skills(row.get('Skills', '')):
            skill_map[skill].append(idx)

    def add_clique_edges(buckets: Dict[str, List[int]], weight: float):
        for profiles in buckets.values():
            if len(profiles) > 1:
                for i in range(len(profiles)):
                    for j in range(i + 1, len(profiles)):
                        u, v = profiles[i], profiles[j]
                        if G.has_edge(u, v):
                            G[u][v]['weight'] += weight
                        else:
                            G.add_edge(u, v, weight=weight)

    add_clique_edges(workplace_map, weight=2.0)
    add_clique_edges(education_map, weight=1.5)
    add_clique_edges(skill_map, weight=1.0)

    # Ensure all nodes present
    for idx in df.index:
        if idx not in G:
            G.add_node(idx)

    # Centralities on weighted graph
    degree_centrality = nx.degree_centrality(G)
    pagerank = nx.pagerank(G, weight='weight') if G.number_of_edges() > 0 else {n: 0.0 for n in G.nodes}
    #clustering = nx.clustering(G, weight='weight') if G.number_of_edges() > 0 else {n: 0.0 for n in G.nodes}

    graph_df = pd.DataFrame({
        'degree_centrality': [degree_centrality.get(i, 0.0) for i in df.index],
        'pagerank': [pagerank.get(i, 0.0) for i in df.index],
        #'clustering_coeff': [clustering.get(i, 0.0) for i in df.index],
    }, index=df.index)

    return graph_df


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    df = df.copy()

    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).apply(clean_text)
        else:
            df[col] = ""

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        else:
            df[col] = 0

    df['combined_text'] = df[TEXT_COLUMNS].apply(lambda row: ' '.join(row.values.astype(str)), axis=1)
    df['text_length'] = df['combined_text'].apply(len)
    df['uniqueness_ratio'] = df['combined_text'].apply(lambda x: len(set(x.split())) / (len(x.split()) + 1e-6))

    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    text_embeddings = sbert_model.encode(df['combined_text'].tolist(), show_progress_bar=False)
    embedding_df = pd.DataFrame(text_embeddings, index=df.index)

    numeric_features_to_scale = df[NUMERIC_COLUMNS + ['text_length', 'uniqueness_ratio']]
    scaler = MinMaxScaler()
    numeric_features_scaled = scaler.fit_transform(numeric_features_to_scale)
    numeric_df = pd.DataFrame(numeric_features_scaled, columns=numeric_features_to_scale.columns, index=df.index)

    graph_df = build_graph_features(df)

    X = pd.concat([embedding_df, numeric_df, graph_df], axis=1)
    y = df['Label'] if 'Label' in df.columns else pd.Series([0] * len(df), index=df.index)

    metadata = {
        'embedding_dim': embedding_df.shape[1],
        'numeric_columns': list(numeric_df.columns),
        'graph_columns': list(graph_df.columns),
        'text_columns': TEXT_COLUMNS,
        'feature_order': list(X.columns.astype(str)),
    }
    return X, y, metadata


def rebuild_verified_db_from_genuine(df: pd.DataFrame, db_path: str) -> None:
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE verified_candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT,
            about TEXT,
            experiences TEXT,
            educations TEXT,
            skills TEXT,
            projects TEXT,
            licenses TEXT,
            honors TEXT,
            languages TEXT,
            connections INTEGER,
            followers INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # Insert genuine profiles
    def safe_get(row, col, default=""):
        return str(row[col]) if col in row and pd.notnull(row[col]) else default

    for _, row in df.iterrows():
        cur.execute(
            """
            INSERT INTO verified_candidates (
                full_name, about, experiences, educations, skills, projects,
                licenses, honors, languages, connections, followers
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                safe_get(row, 'Full Name'), safe_get(row, 'About'), safe_get(row, 'Experiences'),
                safe_get(row, 'Educations'), safe_get(row, 'Skills'), safe_get(row, 'Projects'),
                safe_get(row, 'Licenses'), safe_get(row, 'Honors'), safe_get(row, 'Languages'),
                int(row['Connections']) if 'Connections' in row and pd.notnull(row['Connections']) else 0,
                int(row['Followers']) if 'Followers' in row and pd.notnull(row['Followers']) else 0,
            )
        )

    conn.commit()
    conn.close()


def main():
    print("--- Starting Offline Training Pipeline (Enhanced) ---")
    models_dir = os.path.join(os.getcwd(), 'models')
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_pickle(os.path.join('models', 'LinkedIn_Dataset.pcl')) if os.path.exists(os.path.join('models', 'LinkedIn_Dataset.pcl')) else pd.read_pickle('LinkedIn_Dataset.pcl')

    X, y_raw, metadata = engineer_features(df)
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Level-1: Genuine (0) vs Deceptive (>0)
    y_train_binary = (y_train > 0).astype(int)
    y_test_binary = (y_test > 0).astype(int)

    model_l1 = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        max_depth=8,
        n_estimators=400,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        tree_method='hist'
    )
    model_l1.fit(X_train, y_train_binary)

    preds_l1 = (model_l1.predict_proba(X_test)[:, 1] > 0.5).astype(int)
    print("\nClassification Report (Level-1):")
    print(classification_report(y_test_binary, preds_l1, target_names=['Genuine', 'Deceptive']))

    # Level-2: Only on deceptive class
    deceptive_indices = np.where(y_train_binary == 1)[0]
    model_l2 = None
    if len(deceptive_indices) > 0:
        y_train_deceptive_remapped = y_train[deceptive_indices] - 1
        model_l2 = xgb.XGBClassifier(
            objective='multi:softmax',
            num_class=len(np.unique(y_train_deceptive_remapped)),
            eval_metric='mlogloss',
            max_depth=8,
            n_estimators=300,
            learning_rate=0.07,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            tree_method='hist'
        )
        model_l2.fit(X_train.iloc[deceptive_indices], y_train_deceptive_remapped)

    # SHAP explainer for level-1
    print("\nFitting SHAP TreeExplainer for Level-1...")
    background_sample = X_train.sample(min(200, len(X_train)), random_state=42)
    explainer_l1 = shap.TreeExplainer(model_l1)
    shap_values_background = explainer_l1.shap_values(background_sample)

    # Save artifacts
    joblib.dump(model_l1, os.path.join(models_dir, 'model_level1.pkl'))
    if model_l2 is not None:
        joblib.dump(model_l2, os.path.join(models_dir, 'model_level2.pkl'))
    joblib.dump(encoder, os.path.join(models_dir, 'label_encoder.pkl'))
    joblib.dump(metadata, os.path.join(models_dir, 'feature_metadata.pkl'))
    joblib.dump(background_sample, os.path.join(models_dir, 'shap_background.pkl'))
    joblib.dump(explainer_l1, os.path.join(models_dir, 'shap_explainer_l1.pkl'))
    joblib.dump(MinMaxScaler().fit(np.zeros((1, 1))), os.path.join(models_dir, 'dummy.pkl'))  # placeholder to ensure write perms

    # Save numeric scaler separately
    # Refit scaler exactly as used in engineer_features
    scaler = MinMaxScaler()
    numeric_df = X[[c for c in metadata['numeric_columns']]]
    scaler.fit(numeric_df)
    joblib.dump(scaler, os.path.join(models_dir, 'numeric_scaler.pkl'))

    # Rebuild verified_genuine_candidates.db from genuine subset
    print("\nRebuilding verified_genuine_candidates.db with genuine profiles...")
    genuine_mask = (encoder.transform(y_raw) == 0) if 'Genuine' in list(np.unique(y_raw)) else (y == 0)
    # Fallback: treat label 0 rows as genuine
    if isinstance(y_raw.iloc[0], str):
        genuine_df = df[y_raw == 'Genuine'] if 'Genuine' in set(y_raw) else df[np.array(y) == 0]
    else:
        genuine_df = df[np.array(y) == 0]
    rebuild_verified_db_from_genuine(genuine_df, 'verified_genuine_candidates.db')

    print("\nArtifacts saved to 'models/'. Training complete.")


if __name__ == '__main__':
    main()






