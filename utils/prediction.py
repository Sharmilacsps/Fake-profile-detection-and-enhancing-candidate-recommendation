import joblib
import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer
import shap
import os

class PredictionPipeline:
    def __init__(self):
        """
        Loads all necessary artifacts for making a prediction.
        This version uses corrected paths assuming a 'models' directory.
        """
        print("Initializing Prediction Pipeline...")
        
        # Define paths to your model artifacts
        # This assumes you have a 'models/' folder in your main project directory
        model_dir = 'models'
        self.model_l1 = joblib.load(os.path.join(model_dir, 'model_level1.pkl'))
        self.encoder = joblib.load(os.path.join(model_dir, 'label_encoder.pkl'))
        self.scaler = joblib.load(os.path.join(model_dir, 'numeric_scaler.pkl'))
        self.feature_meta = joblib.load(os.path.join(model_dir, 'feature_metadata.pkl'))
        
        # Load Level-2 model if available
        try:
            self.model_l2 = joblib.load(os.path.join(model_dir, 'model_level2.pkl'))
        except Exception:
            self.model_l2 = None
            
        # SHAP explainer and background
        try:
            self.shap_explainer_l1 = joblib.load(os.path.join(model_dir, 'shap_explainer_l1.pkl'))
            self.shap_background = joblib.load(os.path.join(model_dir, 'shap_background.pkl'))
        except Exception:
            self.shap_explainer_l1 = None
            self.shap_background = None
        
        self.sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Define the column lists your model was trained on
        self.text_columns = self.feature_meta.get('text_columns', [])
        self.numeric_columns_to_keep = [c for c in self.feature_meta.get('numeric_columns', []) if c not in ['text_length','uniqueness_ratio']] + ['text_length','uniqueness_ratio']
        self.graph_columns = self.feature_meta.get('graph_columns', ['degree_centrality', 'pagerank', 'clustering_coeff'])
        self.feature_order = self.feature_meta.get('feature_order', [])
        print("Prediction Pipeline Initialized Successfully.")

    def _clean_text(self, text):
        if pd.isnull(text): return ""
        text = str(text).lower()
        text = re.sub(r"http\S+", " ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def predict(self, profile_data: dict):
        """
        Takes a single new profile as a dictionary, processes it, and returns a prediction.
        Returns 3-class classification: 0=Genuine, 2=Human-written Fake, 3=GPT-Generated Fake
        Note: Any previous 'GPT-Generated Genuine' subtype is mapped to Genuine (0).
        """
        try:
            df = pd.DataFrame([profile_data])

            # 1. Clean data
            for col in self.text_columns:
                if col in df.columns: df[col] = df[col].astype(str).apply(self._clean_text)
            
            for col in self.numeric_columns_to_keep:
                 if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

            # 2. Engineer Features
            df['combined_text'] = df[self.text_columns].apply(lambda row: ' '.join(row.values.astype(str)), axis=1)
            df['text_length'] = df['combined_text'].apply(len)
            df['uniqueness_ratio'] = df['combined_text'].apply(lambda x: len(set(x.split())) / (len(x.split()) + 1e-6))

            embedding = self.sbert_model.encode(df['combined_text'].tolist())
            embedding_df = pd.DataFrame(embedding)

            numeric_raw = df[self.numeric_columns_to_keep]
            numeric_scaled = self.scaler.transform(numeric_raw)
            numeric_df = pd.DataFrame(numeric_scaled, columns=self.numeric_columns_to_keep)

            # Graph features are zero for single inference
            graph_zero = [[0.0 for _ in self.graph_columns]]
            graph_df = pd.DataFrame(graph_zero, columns=self.graph_columns)

            # Assemble and reorder
            assembled = pd.concat([embedding_df, numeric_df, graph_df], axis=1)
            # Ensure column name types match the training metadata (strings)
            assembled.columns = assembled.columns.astype(str)
            if self.feature_order:
                # ensure all columns exist
                for col in self.feature_order:
                    if col not in assembled.columns:
                        assembled[col] = 0.0
                # reorder to match training order
                assembled = assembled[self.feature_order]
            print(f"[Assemble] features={assembled.shape[1]} match={sum([1 for c in assembled.columns if c in set(self.feature_order)])}")

            # Level-1: Genuine vs Deceptive
            proba_l1 = self.model_l1.predict_proba(assembled)[0]
            deceptive_prob = float(proba_l1[1]) if len(proba_l1) > 1 else float(proba_l1[0])
            # Make threshold configurable; default to a slightly stricter 0.6 to reduce false GPT flags
            threshold_env = os.environ.get('DECEPTIVE_THRESHOLD', '').strip()
            try:
                threshold = float(threshold_env) if threshold_env else 0.6
            except ValueError:
                threshold = 0.6
            is_deceptive = deceptive_prob >= threshold
            print(f"[L1] deceptive_prob={deceptive_prob:.3f}, threshold={threshold}")

            # Level-2: If deceptive, classify subtype
            final_label = 0  # Default to Genuine
            subtype_prob = 0.0
            
            if is_deceptive and hasattr(self, 'model_l2') and self.model_l2 is not None:
                try:
                    proba_l2 = self.model_l2.predict_proba(assembled)[0]
                    subtype_label = self.model_l2.predict(assembled)[0]
                    print(f"[L2] is_deceptive=True subtype_label={subtype_label}, proba={proba_l2}")
                    # Robust, configurable mapping with safe default
                    # Default mapping: {0: GPT-Fake, 1: Human-Fake, 2: GPT-Fake}
                    mapping_env = os.environ.get('L2_SUBTYPE_MAPPING', '').strip()
                    safe_mapping = {0: 3, 1: 2, 2: 3}
                    try:
                        # Expect JSON like: "{0:3,1:2,2:3}" or "{"0":3,"1":2,"2":3}"
                        import json as _json
                        parsed = _json.loads(mapping_env) if mapping_env else {}
                        # Normalize keys to int
                        l2_map = {int(k): int(v) for k, v in parsed.items()} if parsed else safe_mapping
                    except Exception:
                        l2_map = safe_mapping
                    final_label = l2_map.get(int(subtype_label), 2)
                    subtype_prob = float(max(proba_l2))
                except Exception as e:
                    print(f"Level-2 prediction failed: {e}")
                    final_label = 2  # Default to Human-written Fake if Level-2 fails
            elif is_deceptive:
                final_label = 2  # Default to Human-written Fake if no Level-2 model

            # Secondary check (optional): If Level-1 says not deceptive, you may allow Level-2 to flag.
            # This is DISABLED by default to avoid false positives on genuine resumes.
            # Enable by setting environment variable ENABLE_L2_SECONDARY=true
            enable_l2_secondary = os.environ.get('ENABLE_L2_SECONDARY', 'false').strip().lower() == 'true'
            if enable_l2_secondary and not is_deceptive and hasattr(self, 'model_l2') and self.model_l2 is not None:
                try:
                    proba_l2 = self.model_l2.predict_proba(assembled)[0]
                    subtype_label = int(self.model_l2.predict(assembled)[0])
                    l2_conf = float(max(proba_l2))
                    print(f"[L2-secondary] subtype_label={subtype_label}, conf={l2_conf:.3f}")
                    # Only flag if L2 is extremely confident; keep L1 risk untouched
                    if subtype_label in (0, 1, 2) and l2_conf >= 0.99:
                        if subtype_label == 1:
                            final_label = 2  # Human-written Fake
                        else:
                            final_label = 3  # GPT-Generated Fake for subtype 0 or 2
                        # Do NOT inflate deceptive_prob here; keep L1 authoritative
                except Exception as e:
                    print(f"Level-2 secondary check failed: {e}")

            # Heuristic fallback: if text looks highly human-like, prefer Human-written Fake over GPT-Fake
            # Trigger only when deceptive and model suggests GPT-Fake with low subtype confidence
            if is_deceptive and final_label == 3:
                # Simple human-likeness cues
                text_sample = df['combined_text'].iloc[0]
                unique_ratio = df['uniqueness_ratio'].iloc[0]
                text_len = df['text_length'].iloc[0]
                l2_low_conf = subtype_prob < 0.75
                has_typos = bool(re.search(r"\bteh\b|\brecieve\b|\bdefinately\b|\boccured\b", text_sample))
                has_first_person = bool(re.search(r"\b(i|my|me|mine)\b", text_sample))
                has_informal = bool(re.search(r"\b\w+n't\b|\bcan't\b|\bdon't\b|\bwon't\b|\bgonna\b", text_sample))
                # If enough human cues present and confidence is low, downgrade to Human-written Fake
                human_cues = sum([unique_ratio > 0.5, text_len < 600, has_typos, has_first_person, has_informal])
                if l2_low_conf and human_cues >= 2:
                    print("[Heuristic] Downgrading GPT-Fake to Human-written Fake due to human-like cues.")
                    final_label = 2

            # SHAP explanation
            explanation = None
            shap_values_data = None
            if self.shap_explainer_l1 is not None:
                shap_values = self.shap_explainer_l1.shap_values(assembled)
                # shap_values may be (n_samples, n_features) for binary margin; take absolute impacts
                impacts = np.abs(shap_values[0]) if isinstance(shap_values, list) else np.abs(shap_values)
                top_idx = np.argsort(impacts[0])[::-1][:10]
                top_features = []
                cols = assembled.columns.tolist()
                for i in top_idx:
                    top_features.append({
                        'feature': str(cols[i]),
                        'impact': float(impacts[0][i]),
                        'value': float(assembled.iloc[0, i]) if isinstance(assembled.iloc[0, i], (int, float, np.floating)) else 0.0
                    })
                explanation = {
                    'top_features': top_features,
                    'shap_values': impacts[0].tolist(),
                    'feature_names': cols,
                    'feature_values': assembled.iloc[0].tolist()
                }

            
            label_names = {0: 'Genuine', 2: 'Human-written Fake', 3: 'GPT-Generated Fake'}
            
            return {
                'label': final_label,
                'label_name': label_names.get(final_label, 'Unknown'),
                'risk_score': deceptive_prob,
                'subtype_prob': subtype_prob,
                'raw_subtype': int(subtype_label) if 'subtype_label' in locals() else None,
                'l1_threshold': threshold,
                'explanation': explanation
            }
        
        except Exception as e:
            print(f"Error during prediction pipeline: {e}")
            return {'label': 1, 'risk_score': 0.99, 'explanation': None}

