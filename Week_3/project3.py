"""
Project 3: AI Recommendation Logic - Tech Stack Recommender
DecodeLabs Industrial Training Kit

Maps a user's raw skills to the most relevant job roles using
Content-Based Filtering (TF-IDF + Cosine Similarity), following
the Input -> Process -> Output (IPO) architecture.

Pipeline:
    1. Ingestion  -> collect user skills (min 3)
    2. Scoring    -> TF-IDF vectorize + cosine similarity
    3. Sorting    -> rank job roles by similarity score
    4. Filtering  -> return Top-N results

Usage:
    python tech_stack_recommender.py
"""

import os
import sys
import csv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Path handling (OS-agnostic - works the same on Windows and Linux)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "raw_skills.csv")

TOP_N = 3          # how many recommendations to show
MIN_SKILLS = 3     # minimum user inputs required (per project spec)


# ---------------------------------------------------------------------------
# STEP 1: INPUT (Ingestion) - load dataset
# ---------------------------------------------------------------------------
def load_job_dataset(path):
    """Read job_role, required_skills pairs from the CSV dataset."""
    if not os.path.exists(path):
        print(f"[ERROR] Dataset not found at: {path}")
        print("Make sure 'raw_skills.csv' is in the same folder as this script.")
        sys.exit(1)

    roles = []
    skill_docs = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            roles.append(row["job_role"].strip())
            skill_docs.append(row["required_skills"].strip())

    if not roles:
        print("[ERROR] Dataset is empty.")
        sys.exit(1)

    return roles, skill_docs


# ---------------------------------------------------------------------------
# STEP 1: INPUT (Ingestion) - collect user preferences
# ---------------------------------------------------------------------------
def get_user_skills():
    """Ask the user for at least MIN_SKILLS comma-separated skills."""
    print("=" * 60)
    print(" AI TECH STACK RECOMMENDER")
    print("=" * 60)
    print(f"Enter at least {MIN_SKILLS} skills or interests, separated by commas.")
    print("Example: Python, Cloud Computing, Automation\n")

    while True:
        raw_input_str = input("Your skills: ").strip()
        skills = [s.strip() for s in raw_input_str.split(",") if s.strip()]

        if len(skills) < MIN_SKILLS:
            print(f"[!] Please enter at least {MIN_SKILLS} skills. "
                  f"You entered {len(skills)}. Try again.\n")
            continue

        return skills


# ---------------------------------------------------------------------------
# STEP 2: PROCESS (Scoring) - vector mapping + similarity math
# ---------------------------------------------------------------------------
def compute_recommendations(user_skills, roles, skill_docs, top_n=TOP_N):
    """
    Build a shared TF-IDF vocabulary space from job-role skill sets and the
    user profile, then rank roles by cosine similarity to the user vector.
    """
    user_profile_text = ", ".join(user_skills)

    # Shared vocabulary: fit TF-IDF on job docs + user profile together,
    # so both live in the exact same feature space (per the "language
    # barrier" principle in the slides).
    corpus = skill_docs + [user_profile_text]

    vectorizer = TfidfVectorizer(token_pattern=r"[A-Za-z0-9\+\#\.]+")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    job_vectors = tfidf_matrix[:-1]     # all rows except the last
    user_vector = tfidf_matrix[-1]      # last row = user profile

    # Cold-start check: if the user vector has no overlap with any known
    # skill terms, cosine similarity will be all zeros.
    if user_vector.nnz == 0:
        return None

    scores = cosine_similarity(user_vector, job_vectors).flatten()

    # STEP 3: Sorting - rank by descending similarity score
    ranked = sorted(zip(roles, scores), key=lambda x: x[1], reverse=True)

    # STEP 4: Filtering - truncate to Top-N
    return ranked[:top_n]


# ---------------------------------------------------------------------------
# STEP 4: OUTPUT - display results
# ---------------------------------------------------------------------------
def display_results(results, fallback_roles=None):
    print("\n" + "=" * 60)
    print(" TOP RECOMMENDATIONS")
    print("=" * 60)

    if results is None:
        # Cold-start fallback: trending / most generalist roles
        print("No direct skill overlap found with our dataset.")
        print("Showing trending fallback roles instead:\n")
        for i, role in enumerate(fallback_roles[:TOP_N], start=1):
            print(f"  {i}. {role}")
        return

    any_nonzero = any(score > 0 for _, score in results)
    if not any_nonzero:
        print("No strong matches found. Try different or more specific skills.")
        return

    for i, (role, score) in enumerate(results, start=1):
        match_pct = round(score * 100, 1)
        print(f"  {i}. {role:<25} -> {match_pct}% match")


def main():
    roles, skill_docs = load_job_dataset(DATA_PATH)
    user_skills = get_user_skills()

    results = compute_recommendations(user_skills, roles, skill_docs)

    # Simple trending fallback = first 3 roles in the dataset
    display_results(results, fallback_roles=roles)

    print("\nDone. Run the script again to try different skills.")


if __name__ == "__main__":
    main()