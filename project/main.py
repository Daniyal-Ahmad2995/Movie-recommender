
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from colorama import Fore, Back, Style, init
import heapq
import warnings

warnings.filterwarnings('ignore')
init(autoreset=True)

# ──────────────────────────────────────────────────────────
# DISPLAY HELPERS
# ──────────────────────────────────────────────────────────

def print_header(text):
    """Print a bold section header."""
    print("\n" + Style.BRIGHT + "=" * 60)
    print(f"  {text}")
    print("=" * 60 + Style.RESET_ALL)

def print_section(text):
    """Print a smaller sub-section divider."""
    print(f"\n{Fore.CYAN}── {text}{Style.RESET_ALL}")
    print(Fore.CYAN + "─" * 40 + Style.RESET_ALL)

def print_success(text):
    print(f"  {Fore.GREEN}✔  {text}{Style.RESET_ALL}")

def print_warning(text):
    print(f"  {Fore.YELLOW}⚠  {text}{Style.RESET_ALL}")

def print_error(text):
    print(f"  {Fore.RED}✘  {text}{Style.RESET_ALL}")

def print_info(text):
    print(f"  {Fore.WHITE}•  {text}{Style.RESET_ALL}")


print_header("HYBRID AI MOVIE RECOMMENDATION SYSTEM")

# ──────────────────────────────────────────────────────────
# PHASE 1: DATA LOADING
# Load the CSV dataset and report basic info to the user.
# ──────────────────────────────────────────────────────────

print_section("Loading Dataset")
print_info("Reading file: random_20000.csv ...")

df = pd.read_csv('random_20000.csv')

print_success(f"Loaded {len(df):,} rows successfully")
print_info(f"Columns found: {df.columns.tolist()}")



# Normalize genre column name
if 'genere' not in df.columns:
    if 'genres' in df.columns:
        df.rename(columns={'genres': 'genere'}, inplace=True)
        print_success("Renamed 'genres' → 'genere'")
    elif 'genre' in df.columns:
        df.rename(columns={'genre': 'genere'}, inplace=True)
        print_success("Renamed 'genre' → 'genere'")

# Extract release year from date string if not already a year column
if 'release_year' not in df.columns:
    if 'release_date' in df.columns:
        df['release_year'] = pd.to_datetime(df['release_date'], errors='coerce').dt.year
        print_success("Extracted 'release_year' from 'release_date'")
    else:
        df['release_year'] = 2010
        print_warning("No year column found — using default: 2010")

# Normalize runtime column name
if 'runtime' not in df.columns:
    if 'run_time' in df.columns:
        df.rename(columns={'run_time': 'runtime'}, inplace=True)
    else:
        df['runtime'] = 120
        print_warning("No runtime column found — using default: 120 min")

# Normalize rating column name
if 'rating' not in df.columns:
    if 'vote_average' in df.columns:
        df.rename(columns={'vote_average': 'rating'}, inplace=True)
    else:
        df['rating'] = 7.0
        print_warning("No rating column found — using default: 7.0")

# Normalize title column name
if 'title' not in df.columns:
    if 'name' in df.columns:
        df.rename(columns={'name': 'title'}, inplace=True)
    else:
        df['title'] = df.index.astype(str)
        print_warning("No title column found — using row index as title")

# Normalize ID column name
if 'id' in df.columns and 'movie_id' not in df.columns:
    df.rename(columns={'id': 'movie_id'}, inplace=True)
elif 'movie_id' not in df.columns:
    df['movie_id'] = range(len(df))

# Add vote_count if missing (used for popularity bonus in scoring)
if 'vote_count' not in df.columns:
    df['vote_count'] = 1000
    print_warning("No vote_count column found — using default: 1000")

# ──────────────────────────────────────────────────────────
# PHASE 2: DATA CLEANING
# Remove invalid rows and fill missing numeric values.
# ──────────────────────────────────────────────────────────

print_section("Cleaning Data")

rows_before = len(df)
df = df.dropna(subset=['genere'])
print_success(f"Removed {rows_before - len(df)} rows with missing genre")

# Convert columns to numeric; coerce errors to NaN
df['rating']       = pd.to_numeric(df['rating'],       errors='coerce')
df['release_year'] = pd.to_numeric(df['release_year'], errors='coerce')
df['runtime']      = pd.to_numeric(df['runtime'],      errors='coerce')

# Fill remaining NaN values with sensible defaults
df['rating']       = df['rating'].fillna(df['rating'].median())
df['release_year'] = df['release_year'].fillna(2010)
df['runtime']      = df['runtime'].fillna(120)

# Remove rows with clearly invalid values
df = df[df['rating']       > 0]
df = df[df['release_year'] >= 1900]
df = df[df['runtime']      > 0]

# ──────────────────────────────────────────────────────────
# Normalize genre text to Title Case so that "action",
# "ACTION", and "Action" all match correctly.
# ──────────────────────────────────────────────────────────
df['genere'] = df['genere'].str.strip().str.title()

# Encode genres as integers for ML models
genre_encoder = LabelEncoder()
df['genre_encoded'] = genre_encoder.fit_transform(df['genere'])

print_success("Data cleaning complete")
print_info(f"Final dataset  : {len(df):,} movies")
print_info(f"Unique genres  : {df['genere'].nunique()}")
print_info(f"Year range     : {df['release_year'].min():.0f} – {df['release_year'].max():.0f}")
print_info(f"Rating range   : {df['rating'].min():.1f} – {df['rating'].max():.1f}")



class CSPModule:


    def __init__(self, df):
        self.df = df

    def filter(self, preferences):
        print_section("CSP — Applying Hard Constraints")
        filtered = self.df.copy()

        # ── Genre filter (strictest constraint) ──────────
        if preferences.get('genres'):
            # Normalize user input to Title Case to match dataset
            normalized = [g.strip().title() for g in preferences['genres']]
            preferences['genres'] = normalized  # update in place for later stages

            filtered = filtered[filtered['genere'].isin(normalized)]
            print_success(f"Genre filter ({', '.join(normalized)}): {len(filtered):,} movies remain")

            if len(filtered) == 0:
                print_error("No movies found for the selected genre(s).")
                available = sorted(self.df['genere'].unique())
                print_info(f"Available genres: {', '.join(available)}")
                return filtered  # return empty — engine will handle it

         # ── Maximum rating filter ─────────────────────────
            if 'max_rating' in preferences:
                 before = len(filtered)
                 filtered = filtered[filtered['rating'] <= preferences['max_rating']]
                 print_success(
                    f"Rating <= {preferences['max_rating']}: "
                    f"{len(filtered):,} movies remain  (removed {before - len(filtered)})"
    )
        
        # ── Year range filter ─────────────────────────────
        if 'year_min' in preferences:
            filtered = filtered[filtered['release_year'] >= preferences['year_min']]
            print_success(f"Year  >= {preferences['year_min']}: {len(filtered):,} movies remain")

        if 'year_max' in preferences:
            filtered = filtered[filtered['release_year'] <= preferences['year_max']]
            print_success(f"Year  <= {preferences['year_max']}: {len(filtered):,} movies remain")

        # ── Runtime range filter ──────────────────────────
        if 'runtime_min' in preferences:
            filtered = filtered[filtered['runtime'] >= preferences['runtime_min']]
            print_success(f"Runtime >= {preferences['runtime_min']} min: {len(filtered):,} movies remain")

        if 'runtime_max' in preferences:
            filtered = filtered[filtered['runtime'] <= preferences['runtime_max']]
            print_success(f"Runtime <= {preferences['runtime_max']} min: {len(filtered):,} movies remain")

        # ── Safety fallback ───────────────────────────────
        # If all constraints together produced zero results,
        # relax everything except genre and try again.
        if len(filtered) == 0 and preferences.get('genres'):
            print_warning("No movies after strict filtering. Relaxing all constraints except genre...")
            filtered = self.df[self.df['genere'].isin(preferences['genres'])].copy()
            print_info(f"Genre-only fallback: {len(filtered):,} movies")

        return filtered


# ══════════════════════════════════════════════════════════
# MODULE 2 — HEURISTIC SCORING
# ──────────────────────────────────────────────────────────
# Responsibility: Soft ranking.
# Assigns a score out of 100 to each candidate movie based
# on how well it matches the user's preferences.
# Genre mismatch receives a heavy penalty so wrong-genre
# movies never float to the top.
# ══════════════════════════════════════════════════════════

class HeuristicModule:
    """
    Scores each movie on a 0–100 scale using weighted criteria:
      - Genre match       : up to 40 points  (penalty if mismatch)
      - Rating quality    : up to 30 points
      - Year proximity    : up to 15 points
      - Runtime proximity : up to 10 points
      - Popularity bonus  : up to  5 points
    """

    def calculate_score(self, movie, preferences):
        score = 0

        # ── Genre (40 pts) ────────────────────────────────
        if preferences.get('genres'):
            if movie['genere'] in preferences['genres']:
                score += 40          # Full points for correct genre
            else:
                score -= 20          # Heavy penalty for wrong genre

        # ── Rating (30 pts) ──────────────────────────────
        # Movies rated 7.0+ are rewarded proportionally.
        # Below 7.0 they get partial credit only.
        rating = movie['rating']
        if rating >= 7.0:
            score += ((rating - 7.0) / 3.0) * 30   # 7.0 → 0 pts, 10.0 → 30 pts
        else:
            score += (rating / 10.0) * 15           # 0–7 → 0–10.5 pts

        # ── Year proximity (15 pts) ──────────────────────
        pref_year  = preferences.get('preferred_year', 2015)
        year_diff  = abs(movie['release_year'] - pref_year)
        score     += max(0, 15 - year_diff * 1.5)   # Lose 1.5 pts per year away

        # ── Runtime proximity (10 pts) ───────────────────
        pref_rt      = preferences.get('preferred_runtime', 120)
        runtime_diff = abs(movie['runtime'] - pref_rt)
        score       += max(0, 10 - runtime_diff / 5) # Lose 1 pt per 5 min away

        # ── Popularity bonus (5 pts) ─────────────────────
        vote_count = movie.get('vote_count', 1000)
        score     += min(5, vote_count / 2000)

        return round(min(100, max(0, score)), 2)

    def rank(self, movies_df, preferences, top_n=50):
        """Score all candidate movies and return the top_n highest."""
        movies_df = movies_df.copy()
        movies_df['heuristic_score'] = movies_df.apply(
            lambda row: self.calculate_score(row, preferences), axis=1
        )
        return movies_df.sort_values('heuristic_score', ascending=False).head(top_n)


# ══════════════════════════════════════════════════════════
# MODULE 3 — A* SEARCH
# ──────────────────────────────────────────────────────────
# Responsibility: Optimal final selection.
# Uses a max-heap (priority queue) to efficiently extract
# the top-N movies from the heuristic-ranked candidates.
# Genre-matched movies receive an additional boost so they
# always rank above equal-scored non-genre movies.
# ══════════════════════════════════════════════════════════

class AStarSearch:
    """
    A* informed search over heuristic-scored candidates.
    The heuristic score acts as the f(n) cost function.
    A priority queue ensures we always expand the most
    promising movie next, stopping once N results are found.
    """

    def __init__(self, df, heuristic):
        self.df        = df
        self.heuristic = heuristic

    def search(self, filtered_df, preferences, n=10):
        print_section("A* Search — Selecting Best Matches")

        if filtered_df.empty:
            print_error("No candidates available for A* search.")
            return []

        candidates = filtered_df.copy()

        # Compute A* cost (= heuristic score) for each candidate
        candidates['a_star_score'] = candidates.apply(
            lambda row: self.heuristic.calculate_score(row, preferences), axis=1
        )

        # Give an extra boost to exact genre matches so they
        # always beat same-scored movies of a different genre.
        if preferences.get('genres'):
            genre_mask = candidates['genere'].isin(preferences['genres'])
            candidates.loc[genre_mask, 'a_star_score'] += 10

        # Build max-heap (Python's heapq is min-heap, so negate score)
        heap = []
        for idx, row in candidates.iterrows():
            heapq.heappush(heap, (-row['a_star_score'], idx, row['movie_id']))

        results    = []
        seen_ids   = set()

        while heap and len(results) < n:
            neg_score, idx, movie_id = heapq.heappop(heap)

            if movie_id in seen_ids:
                continue
            seen_ids.add(movie_id)

            # Fetch the full movie record from the master dataframe
            rows = self.df[self.df['movie_id'] == movie_id]
            if rows.empty:
                continue

            results.append({
                'movie': rows.iloc[0],
                'score': -neg_score
            })

        print_success(f"A* found {len(results)} recommendation(s)")
        return results


# ══════════════════════════════════════════════════════════
# PHASE 3 — K-MEANS CLUSTERING
# ──────────────────────────────────────────────────────────
# Groups movies into 8 clusters based on genre, year, and
# runtime. Used by recommend_by_movie() to find movies that
# are similar in overall profile to a reference film.
# ══════════════════════════════════════════════════════════

print_section("Building K-Means Clusters")

# One-hot encode genres so K-Means can use them numerically
genre_dummies = pd.get_dummies(df['genere'])
cluster_features = pd.concat([genre_dummies, df[['release_year', 'runtime']]], axis=1)

# Standardize features so no single column dominates distance
cluster_scaler         = StandardScaler()
cluster_features_scaled = cluster_scaler.fit_transform(cluster_features)

# Fit K-Means with 8 clusters (good balance for ~20 k movies)
kmeans          = KMeans(n_clusters=8, random_state=42, n_init=10)
df['cluster']   = kmeans.fit_predict(cluster_features_scaled)

print_success("8 clusters created successfully")
for i in range(8):
    count = len(df[df['cluster'] == i])
    bar   = "█" * int(count / len(df) * 40)
    print_info(f"Cluster {i}: {count:>5,} movies  {bar}")


# ══════════════════════════════════════════════════════════
# PHASE 4 — ANN RATING PREDICTOR
# ──────────────────────────────────────────────────────────
# A 3-layer MLP regressor trained to predict a movie's
# expected rating given its genre, year, and runtime.
# Predictions are shown alongside actual ratings in the
# recommendation output as an AI quality estimate.
# ══════════════════════════════════════════════════════════

print_section("Training Neural Network (Rating Predictor)")

genre_dummies_ann  = pd.get_dummies(df['genere'])
ann_features       = pd.concat([genre_dummies_ann, df[['release_year', 'runtime']]], axis=1)

ann_scaler = StandardScaler()
X          = ann_scaler.fit_transform(ann_features)
y          = df['rating'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

ann = MLPRegressor(
    hidden_layer_sizes=(64, 32, 16),  # 3 hidden layers
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,              # Stop if validation loss stops improving
    verbose=False
)

ann.fit(X_train, y_train)
y_pred = ann.predict(X_test)

print_success("Neural network trained successfully")
print_info(f"Mean Squared Error : {mean_squared_error(y_test, y_pred):.4f}")
print_info(f"R² Score           : {r2_score(y_test, y_pred):.4f}")


def predict_rating(movie, ann_model, scaler_model, reference_df):
    """
    Predict the rating of a single movie using the trained ANN.
    Builds a feature vector matching the training format
    (one-hot genre + release_year + runtime).
    """
    genre_columns = pd.get_dummies(reference_df['genere']).columns

    feature_vector = []
    for genre in genre_columns:
        feature_vector.append(1 if movie['genere'] == genre else 0)
    feature_vector.append(movie['release_year'])
    feature_vector.append(movie['runtime'])

    X_single   = np.array(feature_vector).reshape(1, -1)
    X_scaled   = scaler_model.transform(X_single)
    prediction = ann_model.predict(X_scaled)[0]
    return round(float(prediction), 1)


# ══════════════════════════════════════════════════════════
# RECOMMENDATION ENGINE
# ──────────────────────────────────────────────────────────
# Orchestrates the full pipeline:
#   CSP filter → Heuristic rank → A* select → ANN predict
# Exposes two public methods:
#   recommend_by_preferences()  — user-defined criteria
#   recommend_by_movie()        — find similar films
# ══════════════════════════════════════════════════════════

class RecommendationEngine:
    """
    Central controller that wires all AI modules together
    and produces the final ranked recommendation list.
    """

    def __init__(self, df, csp, heuristic, search, kmeans_model, ann_model, scaler_model):
        self.df        = df
        self.csp       = csp
        self.heuristic = heuristic
        self.search    = search
        self.kmeans    = kmeans_model
        self.ann       = ann_model
        self.scaler    = scaler_model

    # ── Recommendation by user preferences ───────────────
    def recommend_by_preferences(self, preferences, n=10):
        print_header("GENERATING RECOMMENDATIONS")

        # Step 1: Hard filter via CSP
        filtered = self.csp.filter(preferences)

        if filtered.empty:
            print_error("No movies match your criteria. Try broadening your filters.")
            return []

        print_success(f"{len(filtered):,} movies passed all filters")

        # Step 2: Soft rank via heuristic (keep top 5× n or 50 minimum)
        pool_size = max(n * 5, 50)
        ranked    = self.heuristic.rank(filtered, preferences, top_n=pool_size)
        print_info(f"Heuristic pool narrowed to: {len(ranked)} candidates")

        # Step 3: A* final selection
        recommendations = self.search.search(ranked, preferences, n)

        # Step 4: Attach ANN predictions and cluster info
        for rec in recommendations:
            rec['predicted_rating'] = predict_rating(
                rec['movie'], self.ann, self.scaler, self.df
            )
            rec['cluster'] = rec['movie']['cluster']

        return recommendations

    # ── Recommendation by reference movie ────────────────
    def recommend_by_movie(self, movie_name, n=10):
        print_header(f"FINDING MOVIES SIMILAR TO: {movie_name.upper()}")

        # Search for exact match first, then partial
        match = self.df[self.df['title'].str.lower() == movie_name.lower()]
        if match.empty:
            match = self.df[
                self.df['title'].str.lower().str.contains(movie_name.lower(), na=False)
            ]

        if match.empty:
            print_error(f"Movie '{movie_name}' not found in the dataset.")
            return []

        source = match.iloc[0]
        print_success(f"Found: {source['title']}")
        print_info(f"Genre   : {source['genere']}")
        print_info(f"Rating  : {source['rating']}/10")
        print_info(f"Year    : {int(source['release_year'])}")

        # Use the same cluster first for truly similar movies
        pool = self.df[
            (self.df['cluster'] == source['cluster']) &
            (self.df['movie_id'] != source['movie_id'])
        ]

        # Widen to same genre if cluster pool is too small
        if len(pool) < n * 2:
            pool = self.df[
                (self.df['genere']   == source['genere']) &
                (self.df['movie_id'] != source['movie_id'])
            ]

        prefs = {
            'genres'           : [source['genere']],
            'min_rating'       : max(5.0, source['rating'] - 1.5),
            'preferred_year'   : source['release_year'],
            'preferred_runtime': source['runtime'],
        }

        ranked          = self.heuristic.rank(pool, prefs, top_n=max(n * 5, 50))
        recommendations = self.search.search(ranked, prefs, n)

        for rec in recommendations:
            rec['predicted_rating'] = predict_rating(
                rec['movie'], self.ann, self.scaler, self.df
            )

        return recommendations

    # ── Display formatted results ─────────────────────────
    def display(self, recommendations, preferences=None):
        """Pretty-print recommendation results to the terminal."""
        if not recommendations:
            return

        print_header("YOUR TOP RECOMMENDATIONS")

        for rank, rec in enumerate(recommendations[:10], start=1):
            movie  = rec['movie']
            title  = str(movie.get('title', f"Movie #{movie.get('movie_id', rank)}"))

            # Show a tick/cross to confirm genre match
            if preferences and preferences.get('genres'):
                genre_tag = f"  {Fore.GREEN}[✓ Match]{Style.RESET_ALL}" \
                            if movie['genere'] in preferences['genres'] \
                            else f"  {Fore.RED}[✗ Mismatch]{Style.RESET_ALL}"
            else:
                genre_tag = ""

            # Score label
            score = rec['score']
            if score >= 80:
                score_label = f"{Fore.GREEN}Excellent Match{Style.RESET_ALL}"
            elif score >= 60:
                score_label = f"{Fore.CYAN}Strong Match{Style.RESET_ALL}"
            elif score >= 40:
                score_label = f"{Fore.YELLOW}Good Match{Style.RESET_ALL}"
            else:
                score_label = f"{Fore.WHITE}Partial Match{Style.RESET_ALL}"

            print(f"\n  {Style.BRIGHT}{rank:>2}. {title[:52]}{Style.RESET_ALL}")
            print(f"      Genre    : {movie['genere']}{genre_tag}")
            print(f"      Rating   : {movie['rating']}/10   "
                  f"| AI Predicted: {rec['predicted_rating']}/10")
            print(f"      Year     : {int(movie['release_year'])}   "
                  f"| Runtime: {int(movie['runtime'])} min")
            print(f"      Score    : {score:.1f}/100  ({score_label})")

            # Contextual explanation lines
            reasons = []
            if preferences and preferences.get('genres') and movie['genere'] in preferences['genres']:
                reasons.append(f"Matches your selected genre '{movie['genere']}'")
            if movie['rating'] >= 8.5:
                reasons.append("Highly rated by audiences (8.5+)")
            if score >= 70:
                reasons.append("Closely aligns with your year and runtime preferences")

            if reasons:
                print(f"      Why      : {' | '.join(reasons)}")

        print()


# ──────────────────────────────────────────────────────────
# INITIALIZE ALL MODULES
# ──────────────────────────────────────────────────────────

csp       = CSPModule(df)
heuristic = HeuristicModule()
search    = AStarSearch(df, heuristic)
engine    = RecommendationEngine(df, csp, heuristic, search, kmeans, ann, ann_scaler)


# ──────────────────────────────────────────────────────────
# UTILITY: GENRE INPUT WITH VALIDATION
# ──────────────────────────────────────────────────────────

def get_genre_input():
    """
    Display all available genres in a grid and accept the
    user's choice. Validates input against the dataset and
    re-prompts on invalid entries. Pressing Enter skips the
    genre filter (all genres are considered).
    """
    available = sorted(df['genere'].unique())

    print(f"\n  Available genres  ({len(available)} total):")
    cols = 5
    for i in range(0, len(available), cols):
        row = available[i : i + cols]
        print("    " + "  |  ".join(f"{g:<18}" for g in row))

    while True:
        raw = input(
            "\n  Enter genre(s) separated by commas  "
            "(or press Enter to include all genres): "
        ).strip()

        # No input → no genre filter
        if not raw:
            print_info("No genre filter applied — all genres will be considered.")
            return []

        entered  = [g.strip().title() for g in raw.split(',')]
        valid    = [g for g in entered if g in available]
        invalid  = [g for g in entered if g not in available]

        if invalid:
            print_warning(f"Genre(s) not recognized: {', '.join(invalid)}")
            if valid:
                print_success(f"Valid genre(s) found: {', '.join(valid)}")
                confirm = input(
                    f"  Continue with only the valid genre(s)? [y / n]: "
                ).strip().lower()
                if confirm == 'y':
                    return valid
            else:
                print_error("None of the entered genres were valid. Please try again.")
            continue   # Re-prompt

        return valid


# ──────────────────────────────────────────────────────────
# UTILITY: SAFE NUMERIC INPUT
# ──────────────────────────────────────────────────────────

def ask_float(prompt, default):
    """Read a float from the user; return default on empty or invalid input."""
    try:
        value = input(prompt).strip()
        return float(value) if value else default
    except ValueError:
        return default

def ask_int(prompt, default):
    """Read an integer from the user; return default on empty or invalid input."""
    try:
        value = input(prompt).strip()
        return int(value) if value else default
    except ValueError:
        return default


# ──────────────────────────────────────────────────────────
# UTILITY: SAVE RECOMMENDATIONS TO CSV
# ──────────────────────────────────────────────────────────

def save_recommendations(recommendations, filename='recommendations.csv'):
    """Export the recommendation list to a CSV file."""
    rows = []
    for rank, rec in enumerate(recommendations, start=1):
        movie = rec['movie']
        rows.append({
            'Rank'            : rank,
            'Title'           : movie.get('title', 'Unknown'),
            'Genre'           : movie['genere'],
            'Actual Rating'   : movie['rating'],
            'AI Predicted'    : rec['predicted_rating'],
            'Year'            : int(movie['release_year']),
            'Runtime (min)'   : int(movie['runtime']),
            'Match Score'     : round(rec['score'], 2),
        })
    pd.DataFrame(rows).to_csv(filename, index=False)
    print_success(f"Recommendations saved to '{filename}'")


# ══════════════════════════════════════════════════════════
# MAIN MENU
# ══════════════════════════════════════════════════════════

def main():
    while True:
        print_header("MAIN MENU")
        print(f"  {Fore.CYAN}1.{Style.RESET_ALL}  Search by Preferences  (genre, rating, year, runtime)")
        print(f"  {Fore.CYAN}2.{Style.RESET_ALL}  Find Similar Movies     (enter a movie title)")
        print(f"  {Fore.CYAN}3.{Style.RESET_ALL}  Browse Top Rated Movies")
        print(f"  {Fore.CYAN}4.{Style.RESET_ALL}  Discover Random Movies")
        print(f"  {Fore.CYAN}5.{Style.RESET_ALL}  Dataset Statistics")
        print(f"  {Fore.CYAN}6.{Style.RESET_ALL}  Exit")

        choice = input(f"\n  {Style.BRIGHT}Your choice (1–6): {Style.RESET_ALL}").strip()

        # ── Option 1: Search by Preferences ──────────────
        if choice == '1':
            print_header("SEARCH BY PREFERENCES")

            preferences = {}

            # Genre
            genres = get_genre_input()
            if genres:
                preferences['genres'] = genres
                print_success(f"Genre(s) selected: {', '.join(genres)}")

            # Rating
            preferences['max_rating'] = ask_float(
                  "  Maximum rating (0–10)  [default: 10] : ", 10
)

            # Year range
            preferences['year_min'] = ask_int(
                "  Earliest release year  [default: 2000] : ", 2000
            )
            preferences['year_max'] = ask_int(
                "  Latest  release year   [default: 2024] : ", 2024
            )

            # Runtime range
            preferences['runtime_min'] = ask_int(
                "  Minimum runtime (min)  [default:   80] : ", 80
            )
            preferences['runtime_max'] = ask_int(
                "  Maximum runtime (min)  [default:  160] : ", 160
            )

            # Soft preferences for scoring
            preferences['preferred_year']    = ask_int(
                "  Ideal release year      [default: 2015] : ", 2015
            )
            preferences['preferred_runtime'] = ask_int(
                "  Ideal runtime (min)     [default:  120] : ", 120
            )

            n = ask_int(
                "\n  How many recommendations?  [default: 10] : ", 10
            )

            # Confirm preferences before running
            print_section("Your Search Criteria")
            print_info(f"Genre(s)      : {', '.join(preferences.get('genres', ['All genres']))}")
            print_info(f"Maximum Rating: {preferences['max_rating']}")
            print_info(f"Year range    : {preferences['year_min']} – {preferences['year_max']}")
            print_info(f"Runtime range : {preferences['runtime_min']} – {preferences['runtime_max']} min")
            print_info(f"Results       : top {n}")

            recommendations = engine.recommend_by_preferences(preferences, n)
            engine.display(recommendations, preferences)

            if recommendations:
                if input("  Save results to CSV? [y / n] : ").strip().lower() == 'y':
                    save_recommendations(recommendations)

        # ── Option 2: Find Similar Movies ─────────────────
        elif choice == '2':
            title = input("\n  Enter a movie title: ").strip()
            if title:
                n = ask_int("  How many similar movies? [default: 10] : ", 10)
                recommendations = engine.recommend_by_movie(title, n)
                engine.display(recommendations)

        # ── Option 3: Top Rated Movies ────────────────────
        elif choice == '3':
            n   = ask_int("\n  How many top movies to show? [default: 20] : ", 20)
            top = df.nlargest(n, 'rating')

            print_header(f"TOP {n} RATED MOVIES")
            for rank, (_, movie) in enumerate(top.iterrows(), start=1):
                title = str(movie.get('title', f"Movie #{movie.get('movie_id', rank)}"))
                print(f"\n  {rank:>3}. {Style.BRIGHT}{title[:52]}{Style.RESET_ALL}")
                print(f"       {movie['genere']:<22} "
                      f"Rating: {movie['rating']}/10   "
                      f"Year: {int(movie['release_year'])}")

        # ── Option 4: Random Movies ───────────────────────
        elif choice == '4':
            n = ask_int("\n  How many random movies to show? [default: 10] : ", 10)
            sample = df.sample(n=min(n, len(df)))

            print_header(f"{n} RANDOM MOVIES")
            for rank, (_, movie) in enumerate(sample.iterrows(), start=1):
                title = str(movie.get('title', f"Movie #{movie.get('movie_id', rank)}"))
                print(f"\n  {rank:>3}. {Style.BRIGHT}{title[:52]}{Style.RESET_ALL}")
                print(f"       {movie['genere']:<22} "
                      f"Rating: {movie['rating']}/10   "
                      f"Year: {int(movie['release_year'])}")

        # ── Option 5: Dataset Statistics ─────────────────
        elif choice == '5':
            print_header("DATASET STATISTICS")
            print_info(f"Total movies   : {len(df):,}")
            print_info(f"Unique genres  : {df['genere'].nunique()}")
            print_info(f"Year range     : {df['release_year'].min():.0f} – {df['release_year'].max():.0f}")
            print_info(f"Rating range   : {df['rating'].min():.1f} – {df['rating'].max():.1f}")
            print_info(f"Runtime range  : {df['runtime'].min():.0f} – {df['runtime'].max():.0f} min")

            print(f"\n  {Style.BRIGHT}Genre Distribution (top 12):{Style.RESET_ALL}")
            counts   = df['genere'].value_counts()
            max_cnt  = counts.max()
            for genre, count in counts.head(12).items():
                bar   = "█" * int(count / max_cnt * 30)
                pct   = count / len(df) * 100
                print(f"    {genre:<22} {bar:<30} {count:>5,}  ({pct:.1f}%)")

        # ── Option 6: Exit ────────────────────────────────
        elif choice == '6':
            print_header("GOODBYE")
            print_info("Thank you for using the Hybrid AI Movie Recommendation System.")
            break

        else:
            print_error("Invalid choice. Please enter a number between 1 and 6.")


# ──────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()