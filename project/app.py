"""
app.py — Streamlit UI for Hybrid AI Movie Recommendation System
Run with:
streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import heapq
import warnings

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg: #0d0d14;
    --surface: #16161f;
    --card: #1e1e2e;
    --accent: #e8c84a;
    --accent2: #c084fc;
    --text: #e2e8f0;
    --muted: #8b8fa8;
    --border: #2a2a3e;
    --green: #4ade80;
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}

/* Header */
.main-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    background: linear-gradient(135deg, #0d0d14 0%, #1a0a2e 50%, #0d0d14 100%);
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}

.main-header h1 {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    font-weight: 900;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

.main-header p {
    color: var(--muted);
    letter-spacing: 2px;
}

/* Cards */
.movie-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.4rem;
    margin-bottom: 1rem;
    position: relative;
}

.movie-card:hover {
    border-color: var(--accent);
}

.movie-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    width: 4px;
    height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent2));
}

.rank-badge {
    position: absolute;
    top: 10px;
    right: 15px;
    font-size: 2rem;
    font-weight: bold;
    color: var(--border);
}

.movie-title {
    font-size: 1.4rem;
    font-weight: bold;
    margin-bottom: 0.5rem;
}

.genre-tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 15px;
    background: rgba(232,200,74,0.1);
    border: 1px solid rgba(232,200,74,0.3);
    color: var(--accent);
    margin-bottom: 0.7rem;
}

.meta-row {
    display: flex;
    gap: 1.5rem;
    flex-wrap: wrap;
}

.meta-item {
    display: flex;
    flex-direction: column;
}

.meta-label {
    font-size: 0.7rem;
    color: var(--muted);
}

.meta-value {
    font-size: 1rem;
    font-weight: 500;
}

.score-bar-outer {
    background: var(--border);
    border-radius: 5px;
    height: 7px;
    margin-top: 10px;
    overflow: hidden;
}

.score-bar-inner {
    height: 7px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
}

.section-title {
    font-size: 1.8rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
}

.stat-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}

.stat-number {
    font-size: 2rem;
    font-weight: bold;
    color: var(--accent);
}

.stat-label {
    color: var(--muted);
}

.stButton > button {
    background: linear-gradient(90deg, var(--accent), #d4a017) !important;
    color: black !important;
    font-weight: bold !important;
    border: none !important;
    border-radius: 8px !important;
}

#MainMenu, footer, header {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# BACKEND CLASSES
# ─────────────────────────────────────────────────────────

class CSPModule:
    def __init__(self, df):
        self.df = df

    def filter(self, preferences):
        filtered = self.df.copy()

        if preferences.get("genres"):
            genres = [g.strip().title() for g in preferences["genres"]]
            filtered = filtered[filtered["genere"].isin(genres)]

        if "min_rating" in preferences:
            filtered = filtered[filtered["rating"] >= preferences["min_rating"]]

        if "year_min" in preferences:
            filtered = filtered[filtered["release_year"] >= preferences["year_min"]]

        if "year_max" in preferences:
            filtered = filtered[filtered["release_year"] <= preferences["year_max"]]

        if "runtime_min" in preferences:
            filtered = filtered[filtered["runtime"] >= preferences["runtime_min"]]

        if "runtime_max" in preferences:
            filtered = filtered[filtered["runtime"] <= preferences["runtime_max"]]

        return filtered


class HeuristicModule:

    def calculate_score(self, movie, preferences):

        score = 0

        if preferences.get("genres"):
            if movie["genere"] in preferences["genres"]:
                score += 40
            else:
                score -= 20

        rating = movie["rating"]

        if rating >= 7:
            score += ((rating - 7) / 3) * 30
        else:
            score += (rating / 10) * 15

        pref_year = preferences.get("preferred_year", 2015)
        score += max(0, 15 - abs(movie["release_year"] - pref_year) * 1.5)

        pref_runtime = preferences.get("preferred_runtime", 120)
        score += max(0, 10 - abs(movie["runtime"] - pref_runtime) / 5)

        score += min(5, movie.get("vote_count", 1000) / 2000)

        return round(min(100, max(0, score)), 2)

    def rank(self, movies_df, preferences, top_n=50):

        movies_df = movies_df.copy()

        movies_df["heuristic_score"] = movies_df.apply(
            lambda row: self.calculate_score(row, preferences),
            axis=1
        )

        return movies_df.sort_values(
            "heuristic_score",
            ascending=False
        ).head(top_n)


class AStarSearch:

    def __init__(self, df, heuristic):
        self.df = df
        self.heuristic = heuristic

    def search(self, filtered_df, preferences, n=10):

        if filtered_df.empty:
            return []

        candidates = filtered_df.copy()

        candidates["a_star_score"] = candidates.apply(
            lambda row: self.heuristic.calculate_score(row, preferences),
            axis=1
        )

        if preferences.get("genres"):
            mask = candidates["genere"].isin(preferences["genres"])
            candidates.loc[mask, "a_star_score"] += 10

        heap = []

        for idx, row in candidates.iterrows():
            heapq.heappush(
                heap,
                (-row["a_star_score"], idx, row["movie_id"])
            )

        results = []
        seen = set()

        while heap and len(results) < n:

            neg_score, idx, movie_id = heapq.heappop(heap)

            if movie_id in seen:
                continue

            seen.add(movie_id)

            rows = self.df[self.df["movie_id"] == movie_id]

            if rows.empty:
                continue

            results.append({
                "movie": rows.iloc[0],
                "score": -neg_score
            })

        return results


# ─────────────────────────────────────────────────────────
# PREDICT RATING
# ─────────────────────────────────────────────────────────

def predict_rating(movie, ann_model, scaler_model, reference_df):

    genre_columns = pd.get_dummies(
        reference_df["genere"]
    ).columns.tolist()

    feature_vector = {
        g: 1 if movie["genere"] == g else 0
        for g in genre_columns
    }

    feature_vector["release_year"] = movie["release_year"]
    feature_vector["runtime"] = movie["runtime"]

    X_single = pd.DataFrame([feature_vector])

    X_scaled = scaler_model.transform(X_single)

    prediction = ann_model.predict(X_scaled)[0]

    return round(float(prediction), 1)


# ─────────────────────────────────────────────────────────
# LOAD EVERYTHING
# ─────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🎬 Loading dataset and training AI...")
def load_everything():

    df = pd.read_csv("random_20000.csv")

    df.columns = df.columns.str.strip().str.lower()

    # Genre
    if "genere" not in df.columns:

        for candidate in ["genres", "genre", "category", "type"]:

            if candidate in df.columns:
                df.rename(columns={candidate: "genere"}, inplace=True)
                break

    # Release Year
    if "release_year" not in df.columns:

        if "release_date" in df.columns:
            df["release_year"] = pd.to_datetime(
                df["release_date"],
                errors="coerce"
            ).dt.year

        elif "year" in df.columns:
            df.rename(columns={"year": "release_year"}, inplace=True)

        else:
            df["release_year"] = 2010

    # Runtime
    if "runtime" not in df.columns:
        df["runtime"] = 120

    # Rating
    if "rating" not in df.columns:

        if "vote_average" in df.columns:
            df.rename(columns={"vote_average": "rating"}, inplace=True)

        else:
            df["rating"] = 7.0

    # Title
    if "title" not in df.columns:

        if "name" in df.columns:
            df.rename(columns={"name": "title"}, inplace=True)

        else:
            df["title"] = df.index.astype(str)

    # Movie ID
    if "movie_id" not in df.columns:
        df["movie_id"] = range(len(df))

    # Vote count
    if "vote_count" not in df.columns:
        df["vote_count"] = 1000

    # Cleaning
    df["genere"] = df["genere"].fillna("Unknown")

    for col in ["rating", "release_year", "runtime"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["rating"] = df["rating"].fillna(df["rating"].median())
    df["release_year"] = df["release_year"].fillna(2010)
    df["runtime"] = df["runtime"].fillna(120)

    df = df[
        (df["rating"] > 0) &
        (df["runtime"] > 0) &
        (df["release_year"] >= 1900)
    ]

    # Genre cleaning
    df["genere"] = df["genere"].astype(str).str.strip()

    if df["genere"].str.contains("-", na=False).mean() > 0.3:
        df["genere"] = df["genere"].str.split("-").str[0]

    if df["genere"].str.contains(",", na=False).mean() > 0.3:
        df["genere"] = df["genere"].str.split(",").str[0]

    if df["genere"].str.contains(r"\|", na=False).mean() > 0.3:
        df["genere"] = df["genere"].str.split(r"\|").str[0]

    df["genere"] = df["genere"].str.title()

    df = df.drop_duplicates(subset=["title"])

    df.reset_index(drop=True, inplace=True)

    # Encoding
    le = LabelEncoder()
    df["genre_encoded"] = le.fit_transform(df["genere"])

    # KMeans
    genre_dummies = pd.get_dummies(df["genere"])

    features = pd.concat([
        genre_dummies,
        df[["release_year", "runtime"]]
    ], axis=1)

    scaler_km = StandardScaler()

    features_scaled = scaler_km.fit_transform(features)

    km = KMeans(
        n_clusters=8,
        random_state=42,
        n_init="auto"
    )

    df["cluster"] = km.fit_predict(features_scaled)

    # ANN
    genre_dummies_ann = pd.get_dummies(df["genere"])

    ann_features = pd.concat([
        genre_dummies_ann,
        df[["release_year", "runtime"]]
    ], axis=1)

    scaler_ann = StandardScaler()

    X = scaler_ann.fit_transform(ann_features)

    y = df["rating"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    ann = MLPRegressor(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        solver="adam",
        max_iter=200,
        random_state=42,
        early_stopping=True
    )

    ann.fit(X_train, y_train)

    predictions = ann.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return df, km, ann, scaler_ann, mse, r2


# ─────────────────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────────────────

try:

    df, kmeans_model, ann_model, ann_scaler, mse, r2 = load_everything()

    csp = CSPModule(df)
    heuristic = HeuristicModule()
    search = AStarSearch(df, heuristic)

    data_ok = True

except FileNotFoundError:

    st.error("❌ random_20000.csv file not found")
    data_ok = False

except Exception as e:

    st.error(f"❌ Error: {e}")
    data_ok = False


if not data_ok:
    st.stop()

# ─────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🎬 AI Movie Recommender</h1>
    <p>Hybrid CSP · Heuristic · A* · Neural Network</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────

accuracy = max(0, min(100, r2 * 100))

with st.sidebar:

    st.markdown("### 🎛️ Navigation")

    page = st.radio(
        "",
        [
            "🔍 Search by Preferences",
            "🎥 Find Similar Movies",
            "⭐ Top Rated",
            "🎲 Random Discovery",
            "📊 Statistics"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(f"""
    ### 🤖 AI Model Info

    **MSE:** {mse:.4f}

    **R² Score:** {r2:.4f}

    **Accuracy:** {accuracy:.2f}%

    **Movies:** {len(df):,}

    **Genres:** {df['genere'].nunique()}

    **Clusters:** 8
    """)

# ─────────────────────────────────────────────────────────
# MOVIE CARD
# ─────────────────────────────────────────────────────────
def render_card(rank, rec, preferences=None):

    movie = rec["movie"]

    title = str(movie.get("title", "Unknown"))

    genre = movie["genere"]

    rating = movie["rating"]

    pred = rec.get("predicted_rating", "—")

    year = int(movie["release_year"])

    runtime = int(movie["runtime"])

    score = rec["score"]

    pct = int(min(score, 100))

    html = f"""
    <div class="movie-card">

        <div class="rank-badge">#{rank}</div>

        <div class="movie-title">{title}</div>

        <span class="genre-tag">{genre}</span>

        <div class="meta-row">

            <div class="meta-item">
                <span class="meta-label">Rating</span>
                <span class="meta-value">⭐ {rating}</span>
            </div>

            <div class="meta-item">
                <span class="meta-label">AI Prediction</span>
                <span class="meta-value">🤖 {pred}</span>
            </div>

            <div class="meta-item">
                <span class="meta-label">Year</span>
                <span class="meta-value">📅 {year}</span>
            </div>

            <div class="meta-item">
                <span class="meta-label">Runtime</span>
                <span class="meta-value">⏱ {runtime} min</span>
            </div>

        </div>

        <div class="score-bar-outer">
            <div class="score-bar-inner"
                 style="width:{pct}%">
            </div>
        </div>

    </div>
    """

    st.markdown(html, unsafe_allow_html=True)
    st.markdown(html, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# PAGE 1
# ─────────────────────────────────────────────────────────

if page == "🔍 Search by Preferences":

    st.markdown(
        '<div class="section-title">Search by Preferences</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        genres = st.multiselect(
            "Genres",
            sorted(df["genere"].unique())
        )

        min_rating = st.slider(
            "Minimum Rating",
            0.0,
            10.0,
            6.5,
            0.1
        )

        year_min, year_max = st.select_slider(
            "Year Range",
            options=list(range(1950, 2025)),
            value=(2000, 2023)
        )

    with col2:

        runtime_min = st.number_input(
            "Minimum Runtime",
            30,
            300,
            80
        )

        runtime_max = st.number_input(
            "Maximum Runtime",
            30,
            300,
            160
        )

        preferred_year = st.number_input(
            "Preferred Year",
            1950,
            2024,
            2015
        )

        preferred_runtime = st.number_input(
            "Preferred Runtime",
            30,
            300,
            120
        )

        n_results = st.slider(
            "Recommendations",
            1,
            20,
            10
        )

    if st.button("🔍 Get Recommendations", use_container_width=True):

        preferences = {
            "genres": genres,
            "min_rating": min_rating,
            "year_min": year_min,
            "year_max": year_max,
            "runtime_min": runtime_min,
            "runtime_max": runtime_max,
            "preferred_year": preferred_year,
            "preferred_runtime": preferred_runtime
        }

        with st.spinner("🤖 AI is finding movies..."):

            filtered = csp.filter(preferences)

            if filtered.empty:

                st.warning("No movies found.")

            else:

                ranked = heuristic.rank(
                    filtered,
                    preferences,
                    top_n=max(50, n_results * 5)
                )

                recs = search.search(
                    ranked,
                    preferences,
                    n_results
                )

                for rec in recs:

                    rec["predicted_rating"] = predict_rating(
                        rec["movie"],
                        ann_model,
                        ann_scaler,
                        df
                    )

                st.success(f"Found {len(recs)} recommendations")

                for i, rec in enumerate(recs, 1):
                    render_card(i, rec, preferences)

# ─────────────────────────────────────────────────────────
# PAGE 2
# ─────────────────────────────────────────────────────────

elif page == "🎥 Find Similar Movies":

    st.markdown(
        '<div class="section-title">Find Similar Movies</div>',
        unsafe_allow_html=True
    )

    movie_name = st.text_input("Movie Title")

    n_results = st.slider(
        "Number of Similar Movies",
        1,
        20,
        10
    )

    if st.button("🔎 Find Similar") and movie_name:

        match = df[
            df["title"]
            .astype(str)
            .str.lower()
            == movie_name.lower()
        ]

        if match.empty:

            match = df[
                df["title"]
                .astype(str)
                .str.lower()
                .str.contains(movie_name.lower(), na=False)
            ]

        if match.empty:

            st.error("Movie not found.")

        else:

            source = match.iloc[0]

            pool = df[
                (df["cluster"] == source["cluster"]) &
                (df["movie_id"] != source["movie_id"])
            ]

            prefs = {
                "genres": [source["genere"]],
                "preferred_year": source["release_year"],
                "preferred_runtime": source["runtime"]
            }

            ranked = heuristic.rank(
                pool,
                prefs,
                top_n=max(50, n_results * 5)
            )

            recs = search.search(
                ranked,
                prefs,
                n_results
            )

            for rec in recs:

                rec["predicted_rating"] = predict_rating(
                    rec["movie"],
                    ann_model,
                    ann_scaler,
                    df
                )

            for i, rec in enumerate(recs, 1):
                render_card(i, rec, prefs)

# ─────────────────────────────────────────────────────────
# PAGE 3
# ─────────────────────────────────────────────────────────

elif page == "⭐ Top Rated":

    st.markdown(
        '<div class="section-title">Top Rated Movies</div>',
        unsafe_allow_html=True
    )

    n = st.slider("How many movies?", 5, 50, 20)

    top = df.nlargest(n, "rating")

    for i, (_, movie) in enumerate(top.iterrows(), 1):

        rec = {
            "movie": movie,
            "score": movie["rating"] * 10,
            "predicted_rating": predict_rating(
                movie,
                ann_model,
                ann_scaler,
                df
            )
        }

        render_card(i, rec)

# ─────────────────────────────────────────────────────────
# PAGE 4
# ─────────────────────────────────────────────────────────

elif page == "🎲 Random Discovery":

    st.markdown(
        '<div class="section-title">Random Discovery</div>',
        unsafe_allow_html=True
    )

    n = st.slider(
        "Random Movies",
        5,
        20,
        10
    )

    if st.button("🎲 Discover!"):

        if len(df) == 0:

            st.warning("No movies available.")

        else:

            sample = df.sample(n=min(n, len(df)))

            for i, (_, movie) in enumerate(sample.iterrows(), 1):

                rec = {
                    "movie": movie,
                    "score": movie["rating"] * 10,
                    "predicted_rating": predict_rating(
                        movie,
                        ann_model,
                        ann_scaler,
                        df
                    )
                }

                render_card(i, rec)

# ─────────────────────────────────────────────────────────
# PAGE 5
# ─────────────────────────────────────────────────────────

elif page == "📊 Statistics":

    st.markdown(
        '<div class="section-title">Dataset Statistics</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    stats = [
        (c1, f"{len(df):,}", "Movies"),
        (c2, f"{df['genere'].nunique()}", "Genres"),
        (c3, f"{df['rating'].mean():.2f}", "Average Rating"),
        (c4, f"{int(df['release_year'].max())}", "Latest Year")
    ]

    for col, number, label in stats:

        col.markdown(f"""
        <div class="stat-box">
            <div class="stat-number">{number}</div>
            <div class="stat-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Genre Distribution")

    counts = df["genere"].value_counts().head(15)

    st.bar_chart(counts)

    st.markdown("### Rating Distribution")

    ratings = pd.cut(df["rating"], bins=10).value_counts().sort_index()

    st.bar_chart(ratings)

    st.markdown("### Movies by Decade")

    df["decade"] = (df["release_year"] // 10 * 10).astype(int)

    decades = df["decade"].value_counts().sort_index()

    st.bar_chart(decades)