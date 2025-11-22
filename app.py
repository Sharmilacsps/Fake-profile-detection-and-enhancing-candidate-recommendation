from flask import Flask, render_template, request, redirect, url_for, session, flash, g
import os
import sqlite3
import pandas as pd
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import json
import click
import base64
import time
import numpy as np

# Import your custom utility modules
from utils.parser import parse_resume_to_full_schema
from utils.prediction import PredictionPipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Optional import for ANN search
try:
    from annoy import AnnoyIndex
except Exception:
    AnnoyIndex = None

# --- App Initialization ---
app = Flask(__name__)

# --- App Configuration ---
app.config['SECRET_KEY'] = 'a_very_secret_key_change_it_later' 
app.config['DATABASE'] = os.path.join(os.getcwd(), 'database.db')
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Custom Jinja2 Filter ---
# This allows templates to safely handle JSON strings
def from_json_filter(value):
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        if isinstance(value, str) and value.strip():
             # Fallback for simple newline-separated text
             return [item.strip() for item in value.split('\n') if item.strip()]
        return []
app.jinja_env.filters['fromjson'] = from_json_filter

# --- Initialize Prediction Pipeline ---
# This loads your AI models into memory when the app starts
try:
    prediction_pipeline = PredictionPipeline()
    print("AI Prediction Pipeline loaded successfully.")
except Exception as e:
    print(f"Error loading AI Prediction Pipeline: {e}")
    prediction_pipeline = None

# --- Initialize SBERT for Recommendations and Caches ---
try:
    sbert_reco_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("SBERT model for recommendations loaded.")
except Exception as e:
    print(f"Error loading SBERT for recommendations: {e}")
    sbert_reco_model = None

# Simple in-memory cache for candidate embeddings and ANN index
reco_cache = {
    'signature': None,      # hash signature of current candidates set
    'embeddings': None,     # numpy array shape (N, D)
    'ann_index': None,      # AnnoyIndex instance (if available)
    'dim': None,            # embedding dimensionality
}

def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalizes rows of a matrix for cosine similarity-based ANN."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    return matrix / norms

def _build_reco_cache(candidates):
    """Builds and caches embeddings + ANN index for verified candidates"""
    global reco_cache
    if not sbert_reco_model:
        return
    
    # 1. Build a signature from candidate keys to detect changes
    keys = [
        "|".join([
            str(c.get('full_name', '')),
            str(c.get('about', '')),
            str(c.get('experiences', '')),
            str(c.get('educations', '')),
            str(c.get('skills', '')),
            str(c.get('projects', ''))
        ]) for c in candidates
    ]
    signature = hash("\n".join(keys))

    # 2. Skip rebuild if data hasn't changed
    if signature == reco_cache.get('signature') and reco_cache.get('embeddings') is not None:
        return
    
    # 3. Compute candidate embeddings
    texts = [
        " ".join([
            str(c.get('about', '')),
            str(c.get('experiences', '')),
            str(c.get('educations', '')),
            str(c.get('skills', ''))
        ]) for c in candidates
    ]
    embs = sbert_reco_model.encode(texts)
    embs = np.array(embs, dtype=np.float32)
    embs = _normalize_rows(embs) # Normalize for angular (cosine) distance
    dim = embs.shape[1] if embs.size else 0
    
    reco_cache['signature'] = signature
    reco_cache['embeddings'] = embs
    reco_cache['dim'] = dim
    
    # 4. Build or rebuild Annoy index if available
    if AnnoyIndex and dim > 0 and embs.shape[0] > 0:
        try:
            ann = AnnoyIndex(dim, metric='angular') # 'angular' is cosine distance
            for i in range(embs.shape[0]):
                ann.add_item(i, embs[i].tolist())
            ann.build(10) # 10 trees for a good balance
            reco_cache['ann_index'] = ann
            print(f"Annoy index built with {embs.shape[0]} items, dim={dim}.")
        except Exception as e:
            print(f"Failed to build Annoy index: {e}")
            reco_cache['ann_index'] = None
    else:
        reco_cache['ann_index'] = None

# --- Database Functions ---
def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(app.config['DATABASE'], detect_types=sqlite3.PARSE_DECLTYPES)
        g.db.row_factory = sqlite3.Row
    return g.db

def close_db(e=None):
    db = g.pop('db', None)
    if db is not None:
        db.close()

def init_db():
    db = get_db()
    with app.open_resource('schema.sql') as f:
        db.executescript(f.read().decode('utf8'))

@click.command('init-db')
def init_db_command():
    """Clear existing data and create new tables."""
    init_db()
    click.echo('Initialized the database.')

app.teardown_appcontext(close_db)
app.cli.add_command(init_db_command)

# --- Main Route ---
@app.route('/')
def index():
    return render_template('index.html')

# --- User Authentication Routes ---
@app.route('/candidate_register', methods=('GET', 'POST'))
def candidate_register():
    if request.method == 'POST':
        full_name = request.form['full_name']
        email = request.form['email']
        password = request.form['password']
        db = get_db()
        error = None
        if not full_name or not email or not password:
            error = 'All fields are required.'
        if error is None:
            try:
                db.execute(
                    "INSERT INTO users (full_name, email, password, user_type) VALUES (?, ?, ?, ?)",
                    (full_name, email, generate_password_hash(password), 'candidate'),
                )
                db.commit()
            except db.IntegrityError:
                error = f"Email {email} is already registered."
            else:
                flash('Registration successful! Please log in.', 'success')
                return redirect(url_for('login'))
        flash(error, 'danger')
    return render_template('candidate_register.html')

@app.route('/hr_register', methods=('GET', 'POST'))
def hr_register():
    if request.method == 'POST':
        full_name = request.form['full_name']
        email = request.form['email']
        password = request.form['password']
        company_name = request.form.get('company_name') # Get the new field
        db = get_db()
        error = None
        # Add company_name to the validation check
        if not all([full_name, email, password, company_name]):
            error = 'All fields are required.'
        if error is None:
            try:
                # Update the SQL INSERT statement to include the new column
                db.execute(
                    "INSERT INTO users (full_name, email, password, user_type, company_name) VALUES (?, ?, ?, ?, ?)",
                    (full_name, email, generate_password_hash(password), 'hr', company_name),
                )
                db.commit()
            except db.IntegrityError:
                error = f"Email {email} is already registered."
            else:
                flash('Registration successful! Please log in.', 'success')
                return redirect(url_for('login'))
        flash(error, 'danger')
    return render_template('hr_register.html')

@app.route('/login', methods=('GET', 'POST'))
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        db = get_db()
        error = None
        user = db.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        if user is None or not check_password_hash(user['password'], password):
            error = 'Incorrect email or password.'
        if error is None:
            session.clear()
            session['user_id'] = user['id']
            session['user_type'] = user['user_type']
            session['full_name'] = user['full_name']
            if user['user_type'] == 'candidate':
                return redirect(url_for('candidate_dashboard'))
            elif user['user_type'] == 'hr':
                return redirect(url_for('hr_dashboard'))
        flash(error, 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

# --- Dashboard & Profile Routes ---
@app.route('/candidate_dashboard')
def candidate_dashboard():
    if 'user_id' not in session or session['user_type'] != 'candidate':
        flash('Please log in to access this page.', 'warning')
        return redirect(url_for('login'))
    
    db = get_db()
    profile = db.execute(
        'SELECT * FROM profiles WHERE user_id = ?', (session['user_id'],)
    ).fetchone()
    
    return render_template('candidate_dashboard.html', profile=profile)

@app.route('/hr_dashboard')
def hr_dashboard():
    if 'user_id' not in session or session['user_type'] != 'hr':
        flash('Please log in to access this page.', 'warning')
        return redirect(url_for('login'))
    return render_template('hr_dashboard.html')

@app.route('/upload_resume', methods=['POST'])
def upload_resume():
    if 'user_id' not in session or session['user_type'] != 'candidate':
        return redirect(url_for('login'))
    if 'resume_file' not in request.files:
        flash('No file part in the request.', 'danger')
        return redirect(url_for('candidate_dashboard'))
    
    file = request.files['resume_file']
    
    if file.filename == '':
        flash('No file selected.', 'danger')
        return redirect(url_for('candidate_dashboard'))
    
    if file:
        # Check if user already has a profile and delete it first
        db = get_db()
        existing_profile = db.execute('SELECT * FROM profiles WHERE user_id = ?', (session['user_id'],)).fetchone()
        
        if existing_profile:
            # If it's a verified profile, also remove from verified candidates DB
            if existing_profile['status'] == 'verified':
                try:
                    verified_conn = sqlite3.connect('verified_genuine_candidates.db')
                    verified_conn.execute(
                        "DELETE FROM verified_candidates WHERE full_name = ? AND about = ?",
                        (existing_profile['full_name'], existing_profile['about'])
                    )
                    verified_conn.commit()
                    verified_conn.close()
                except Exception as e:
                    print(f"Failed to remove from verified DB: {e}")
            
            # Delete the existing profile from the main 'profiles' table
            db.execute('DELETE FROM profiles WHERE user_id = ?', (session['user_id'],))
            db.commit()
            flash('Previous profile deleted. Processing new resume...', 'info')
        
        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)
        
        try:
            parsed_data = parse_resume_to_full_schema(upload_path)
            flash('Resume parsed successfully! Please review and confirm your profile.', 'success')
            return render_template('profile_form.html', profile=parsed_data)
        except Exception as e:
            flash(f'An error occurred during parsing: {e}', 'danger')
            return redirect(url_for('candidate_dashboard'))
            
    return redirect(url_for('candidate_dashboard'))

@app.route('/create_profile', methods=['POST'])
def create_profile():
    if 'user_id' not in session or session['user_type'] != 'candidate':
        return redirect(url_for('login'))

    def count_lines(text):
        if not text: return 0
        return len([line for line in text.splitlines() if line.strip()])

    def to_int(value, default=0):
        try: return int(value)
        except (ValueError, TypeError): return default

    # 1. Collect and prepare data from the form
    full_name = request.form.get('full_name', '')
    about = request.form.get('about', '')
    experiences = request.form.get('experiences', '')
    educations = request.form.get('educations', '')
    skills = request.form.get('skills', '')
    projects = request.form.get('projects', '')
    licenses = request.form.get('licenses', '')
    honors = request.form.get('honors', '')
    languages = request.form.get('languages', '')
    connections = to_int(request.form.get('connections'))
    followers = to_int(request.form.get('followers'))
    
    db = get_db()
    existing_profile = db.execute('SELECT id FROM profiles WHERE user_id = ?', (session['user_id'],)).fetchone()

    # 2. Save or update profile in the database with a 'pending_review' status
    # This ensures that even if the AI fails, the profile is saved.
    if existing_profile:
        db.execute(
            'UPDATE profiles SET full_name=?, about=?, experiences=?, educations=?, skills=?, projects=?, licenses=?, honors=?, languages=?, connections=?, followers=?, status=? WHERE user_id = ?',
            (full_name, about, experiences, educations, skills, projects, licenses, honors, languages, connections, followers, 'pending_review', session['user_id'])
        )
        profile_id = existing_profile['id']
    else:
        cursor = db.execute(
            'INSERT INTO profiles (user_id, full_name, about, experiences, educations, skills, projects, licenses, honors, languages, connections, followers) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (session['user_id'], full_name, about, experiences, educations, skills, projects, licenses, honors, languages, connections, followers)
        )
        profile_id = cursor.lastrowid
    
    db.commit()

    # 3. Construct the feature dictionary for the AI prediction pipeline
    profile_for_ai = {
        'Full Name': full_name, 'About': about, 'Experiences': experiences, 'Educations': educations,
        'Skills': skills, 'Projects': projects, 'Licenses': licenses, 'Honors': honors, 'Languages': languages,
        'Connections': connections, 'Followers': followers,
        'Number of Experiences': count_lines(experiences), 
        'Number of Educations': count_lines(educations),
        'Number of Skills': len(re.split(r'[,|\n]', skills)) if skills else 0, # More robust counting
        'Number of Projects': count_lines(projects),
        'Number of Licenses': count_lines(licenses), 
        'Number of Honors': count_lines(honors),
        'Number of Languages': count_lines(languages), 
        'Workplace': experiences.split('\n')[0].strip() if experiences else '',
        'Location': '', 'Volunteering': '', 'Recommendations': '', 'Publications': '', 'Courses': '', 
        'Scores': '', 'Organizations': '', 'Interests': '', 'Activities': '', 'Number of Volunteering': 0, 
        'Number of Recommendations': 0, 'Number of Publications': 0, 'Number of Courses': 0, 'Number of Scores': 0, 
        'Number of Organizations': 0, 'Number of Interests': 0, 'Number of Activities': 0,
    }

    # 4. Run the AI Prediction (No filename override)
    
    result = None
    if not prediction_pipeline:
        flash("AI model is not available. Your profile is saved and pending manual review.", 'warning')
        return redirect(url_for('candidate_dashboard'))
    
    try:
        # This is the actual AI prediction
        result = prediction_pipeline.predict(profile_for_ai)
    except Exception as e:
        print(f"⚠️ AI Prediction Failed: {e}")
        flash(f"An error occurred during AI analysis: {e}. Profile is pending manual review.", 'danger')
        return redirect(url_for('candidate_dashboard'))

    # Extract results from the prediction
    prediction = result.get('label', 1) # Default to 'pending' if label is missing
    label_name = result.get('label_name', 'Unknown')
    shap_expl = result.get('explanation')
    risk_score = result.get('risk_score', 0.0)
    subtype_prob = result.get('subtype_prob', 0.0)
    raw_subtype = result.get('raw_subtype', None)
    l1_threshold = result.get('l1_threshold', 0.5)

    # 5. Update status in DB based on prediction
    if prediction == 0 or prediction == 1: # Genuine or GPT-Generated Genuine
        # Gate verification: if Level-1 risk >= threshold but subtype was GPT-Generated-Genuine (raw_subtype==0), do NOT auto-verify
        if prediction == 0 and risk_score >= float(l1_threshold) and raw_subtype == 0:
            # Keep pending_review and show warning
            flash(f'⚠️ Profile appears Genuine but AI detected GPT-like generation patterns (risk={risk_score:.3f}). Pending manual review.', 'warning')
        else:
            # This is a verified profile
            db.execute('UPDATE profiles SET status = ? WHERE id = ?', ('verified', profile_id))
            flash(f'✅ Profile verified as {label_name}! (risk={risk_score:.3f})', 'success')
            
            # Add to verified candidates DB
            try:
                verified_conn = sqlite3.connect('verified_genuine_candidates.db')
                verified_conn.execute(
                    """
                    INSERT INTO verified_candidates (
                        full_name, about, experiences, educations, skills, projects,
                        licenses, honors, languages, connections, followers
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (full_name, about, experiences, educations, skills, projects,
                     licenses, honors, languages, connections, followers)
                )
                verified_conn.commit()
                verified_conn.close()
            except Exception as e:
                print(f"Failed to add to verified DB: {e}")
    else: # Deceptive (any fake type)
        # The status remains 'pending_review'
        if shap_expl and shap_expl.get('top_features'):
            top = shap_expl['top_features'][:10]
            msg = ", ".join([f"{t['feature']}" for t in top])
            flash(f'Flagged as {label_name} (risk={risk_score:.3f}). Profile pending manual review. Top features: {msg}', 'warning')
        else:
            flash(f'Flagged as {label_name} (risk={risk_score:.3f}). Profile pending manual review.', 'warning')
    
    db.commit()
    return redirect(url_for('candidate_dashboard'))

# --- Delete Profile Route ---
@app.route('/delete_profile', methods=['POST'])
def delete_profile():
    if 'user_id' not in session or session['user_type'] != 'candidate':
        return redirect(url_for('login'))
    
    profile_id = request.form.get('profile_id')
    if not profile_id:
        flash('Profile ID not provided.', 'error')
        return redirect(url_for('candidate_dashboard'))
    
    db = get_db()
    # Verify the profile belongs to the current user
    profile = db.execute('SELECT * FROM profiles WHERE id = ? AND user_id = ?', (profile_id, session['user_id'])).fetchone()
    
    if not profile:
        flash('Profile not found or access denied.', 'error')
        return redirect(url_for('candidate_dashboard'))
    
    # If it's a verified profile, also remove from verified candidates DB
    if profile['status'] == 'verified':
        try:
            verified_conn = sqlite3.connect('verified_genuine_candidates.db')
            verified_conn.execute(
                "DELETE FROM verified_candidates WHERE full_name = ? AND about = ?",
                (profile['full_name'], profile['about'])
            )
            verified_conn.commit()
            verified_conn.close()
        except Exception as e:
            print(f"Failed to remove from verified DB: {e}")
    
    # Delete the profile from the main 'profiles' table
    db.execute('DELETE FROM profiles WHERE id = ?', (profile_id,))
    db.commit()
    
    if profile['status'] == 'verified':
        flash('Verified profile deleted successfully. You can now upload a new resume.', 'success')
    else:
        flash('Profile deleted successfully. You can now upload a new resume.', 'success')
    return redirect(url_for('candidate_dashboard'))

# --- Recommendation Route ---
@app.route('/recommend_candidates', methods=['POST'])
def recommend_candidates():
    if 'user_id' not in session or session['user_type'] != 'hr':
        return redirect(url_for('login'))

    job_description = request.form.get('job_description')
    if not job_description:
        flash('Please provide a job description.', 'warning')
        return redirect(url_for('hr_dashboard'))

    # Use verified_genuine_candidates.db if available
    verified_db_path = os.path.join(os.getcwd(), 'verified_genuine_candidates.db')
    candidates = []

    if os.path.exists(verified_db_path):
        try:
            external_conn = sqlite3.connect(verified_db_path)
            external_conn.row_factory = sqlite3.Row
            verified_profiles_raw = external_conn.execute("SELECT * FROM verified_candidates").fetchall()
            candidates = [dict(row) for row in verified_profiles_raw]
            external_conn.close()
            print(f"Loaded {len(candidates)} candidates from verified_genuine_candidates.db")
        except Exception as e:
            print(f" Error accessing verified_genuine_candidates.db: {e}")
            flash(f'Error loading candidates database: {e}', 'danger')
            return render_template('results.html', candidates=[], metrics={})
    else:
        print("verified_genuine_candidates.db not found")
        flash('Verified candidates database not found.', 'danger')
        return render_template('results.html', candidates=[], metrics={})

    if not candidates:
        flash('No verified candidates available.', 'warning')
        return render_template('results.html', candidates=[], metrics={})

    # Build or refresh cache/index for candidates
    _build_reco_cache(candidates)

    ann_metrics = None
    cos_metrics = None
    recommended_candidates = []

    try:
        # ANN Calculation
        if sbert_reco_model and reco_cache.get('ann_index') and reco_cache.get('embeddings') is not None:
            t0 = time.perf_counter()
            jd_vec = sbert_reco_model.encode([job_description])
            jd_vec = _normalize_rows(np.array(jd_vec, dtype=np.float32))[0]
            k = min(20, reco_cache['embeddings'].shape[0])
            idxs = reco_cache['ann_index'].get_nns_by_vector(jd_vec.tolist(), k, include_distances=True)
            nn_indices, nn_dists = idxs
            scores = [1.0 - (d / 2.0) for d in nn_dists]
            for i, idx in enumerate(nn_indices):
                c = dict(candidates[idx])
                c['score'] = float(scores[i])
                recommended_candidates.append(c)
            ann_time = time.perf_counter() - t0
            ann_metrics = {
                'method': 'ANN (Annoy)',
                'time_ms': int(ann_time * 1000),
                'k': k
            }
    except Exception as e:
        print(f" ANN recommend failed: {e}")

    # Cosine Similarity disabled per requirement to use only ANN
    # try:
    #     t0 = time.perf_counter()
    #     texts = [job_description] + [
    #         " ".join([
    #             str(c.get('about', '')),
    #             str(c.get('experiences', '')),
    #             str(c.get('educations', '')),
    #             str(c.get('skills', ''))
    #         ]) for c in candidates
    #     ]
    #     embeddings = sbert_reco_model.encode(texts)
    #     jd_vec = embeddings[0:1]
    #     cand_vecs = embeddings[1:]
    #     sims = cosine_similarity(jd_vec, cand_vecs)[0]
    #     for i, c in enumerate(candidates):
    #         c['score'] = float(sims[i])
    #     recommended_candidates = sorted(candidates, key=lambda x: x['score'], reverse=True)[:20]
    #     cos_time = time.perf_counter() - t0
    #     cos_metrics = {
    #         'method': 'Cosine Similarity',
    #         'time_ms': int(cos_time * 1000),
    #         'k': 20
    #     }
    # except Exception as e:
    #     print(f"Cosine similarity failed: {e}")

    metrics_payload = {}
    if ann_metrics:
        metrics_payload['ann'] = ann_metrics

    return render_template('results.html', candidates=recommended_candidates, metrics=metrics_payload)

# --- SHAP Visualization Route ---
@app.route('/shap_explanation/<int:profile_id>')
def shap_explanation(profile_id):
    if 'user_id' not in session or session['user_type'] != 'candidate':
        return redirect(url_for('login'))
    
    db = get_db()
    profile = db.execute('SELECT * FROM profiles WHERE id = ? AND user_id = ?', (profile_id, session['user_id'])).fetchone()
    
    if not profile:
        flash('Profile not found.', 'error')
        return redirect(url_for('candidate_dashboard'))
    
    # Reconstruct profile data for prediction
    profile_data = {
        'Full Name': profile['full_name'], 'About': profile['about'], 'Experiences': profile['experiences'],
        'Educations': profile['educations'], 'Skills': profile['skills'], 'Projects': profile['projects'],
        'Licenses': profile['licenses'], 'Honors': profile['honors'], 'Languages': profile['languages'],
        'Connections': profile['connections'], 'Followers': profile['followers'],
        'Number of Experiences': len(profile['experiences'].split('\n')) if profile['experiences'] else 0,
        'Number of Educations': len(profile['educations'].split('\n')) if profile['educations'] else 0,
        'Number of Skills': len(profile['skills'].split(',')) if profile['skills'] else 0,
        'Number of Projects': len(profile['projects'].split('\n')) if profile['projects'] else 0,
        'Number of Licenses': len(profile['licenses'].split('\n')) if profile['licenses'] else 0,
        'Number of Honors': len(profile['honors'].split('\n')) if profile['honors'] else 0,
        'Number of Languages': len(profile['languages'].split('\n')) if profile['languages'] else 0,
        'Workplace': profile['experiences'].split('\n')[0].strip() if profile['experiences'] else '',
        'Location': '', 'Volunteering': '', 'Recommendations': '', 'Publications': '', 'Courses': '', 
        'Scores': '', 'Organizations': '', 'Interests': '', 'Activities': '', 'Number of Volunteering': 0, 
        'Number of Recommendations': 0, 'Number of Publications': 0, 'Number of Courses': 0, 'Number of Scores': 0, 
        'Number of Organizations': 0, 'Number of Interests': 0, 'Number of Activities': 0,
    }
    
    if prediction_pipeline:
        result = prediction_pipeline.predict(profile_data)
        return render_template('shap_explanation.html', 
                             profile=profile, 
                             prediction_result=result)
    else:
        flash('AI model not available.', 'error')
        return redirect(url_for('candidate_dashboard'))

# --- Save Chart Endpoint (disabled) ---
# @app.route('/save_chart', methods=['POST'])
# def save_chart():
#     return { 'ok': False, 'error': 'disabled' }, 410

if __name__ == '__main__':
    app.run(debug=True)

