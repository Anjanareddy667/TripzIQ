"""TripzIQ reusable feature and recommendation utilities.

Derived from the TripzIQ notebook. This module contains preprocessing,
TF-IDF similarity, recommendation/scoring, budget, squad, and trip-stack logic.
"""

import numpy as np
import pandas as pd
df = pd.read_excel('indian_travel_destinations.xlsx')

df = df[[
    "destination_id",
    "destination",
    "state",
    "destination_type",
    "activity_tags",
    "travel_style",
    "user_preference_tags",
    "description",

    "budget_min",
    "budget_max",
    "duration_days",
    "ideal_trip_duration",

    "family_friendly",
    "couple_friendly",
    "solo_friendly",
    "trip_type",

    "rating",
    "popularity_score",
    "crowd_level",

    "season",
    "safety_level",
    "solo_female_safety_score",

    "attractions",
    "activities",
    "top_10_activities",
    "nearby_sightseeing",

    "accommodation_type",
    "top_5_hotels",
    "homestay_options",
    "accommodation_data_type",

    "transport",
    "connectivity",

    "day_wise_plan",

    "latitude",
    "longitude",
    "geocoded_address",

    "weather",
    "local_festival",
    "age_group_suitability",
    "difficulty_level"
]]

df["tags"] = (

    (df["attractions"].fillna("") + " ") * 4
    + (df["top_10_activities"].fillna("") + " ") * 4
    + (df["nearby_sightseeing"].fillna("") + " ") * 3
    + (df["destination"].fillna("") + " ") * 2
    + df["state"].fillna("") + " "

    + df["destination_type"].fillna("") + " "
    + df["activity_tags"].fillna("") + " "
    + df["travel_style"].fillna("") + " "
    + df["user_preference_tags"].fillna("") + " "
    + df["trip_type"].fillna("") + " "

    + df["season"].fillna("") + " "

    + df["safety_level"].fillna("") + " "
    + df["crowd_level"].fillna("") + " "

    + np.where(df["family_friendly"].fillna(0) == 1, "family_friendly ", "")
    + np.where(df["couple_friendly"].fillna(0) == 1, "couple_friendly ", "")
    + np.where(df["solo_friendly"].fillna("").astype(str).str.lower() == "yes", "solo_friendly ", "")

)

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):

  text = str(text).lower()

  text = re.sub(r'[^a-zA-Z\s]', '', text)

  words = text.split()

  words = [word for word in words if word not in stop_words]

  words = [lemmatizer.lemmatize(word) for word in words]

  return " ".join(words)

df['tags'] = df['tags'].apply(preprocess_text)

df = df.reset_index(drop = True)

indices = pd.Series(df.index,index = df['destination']).drop_duplicates()
indices

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    stop_words="english",
    sublinear_tf=True
)

tfidf_matrix = tfidf.fit_transform(df['tags'])

from math import radians, sin, cos, sqrt, atan2

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * R * atan2(sqrt(a), sqrt(1-a))

def estimate_intercity_travel_cost(distance_km, rate_per_km=1.5):
    """Estimate round-trip intercity travel cost."""
    return round(float(distance_km) * 2 * rate_per_km, 2)


def group_label(members):
    if members == 1:
        return "Solo"
    elif members == 2:
        return "Couple"
    elif members <= 5:
        return "Family"
    return "Friends"

from sklearn.metrics.pairwise import cosine_similarity

def recommend(destination, n = 10):
  if destination not in indices:
    return ['destination not found']

  idx = indices[destination]
  sim_score = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
  similar_idx = sim_score.argsort()[::-1][1:n+1]
  return df['destination'].iloc[similar_idx]

def calculate_hidden_gem_score(data):
    """
    Hidden gem = high rating + low popularity + low/medium crowd
    """
    popularity_inverse = 1 - (data["popularity_score"] / 100)

    crowd_map = {"Low": 1.0, "Medium": 0.6, "High": 0.0}
    crowd_score = data["crowd_level"].map(crowd_map).fillna(0.3)

    rating_score = data["rating"].fillna(0) / 5

    hidden_gem_score = (popularity_inverse * 0.35) + (crowd_score * 0.35) + (rating_score * 0.30)
    return hidden_gem_score

import re as _re
from datetime import datetime

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
}

def parse_season_ranges(season_str):
    ranges = []
    for part in str(season_str).split(","):
        part = part.strip()
        match = _re.match(r"(\w{3})-(\w{3})", part)
        if match:
            start, end = match.groups()
            if start in MONTH_MAP and end in MONTH_MAP:
                ranges.append((MONTH_MAP[start], MONTH_MAP[end]))
    return ranges

def is_month_in_range(month, ranges):
    for start, end in ranges:
        if start <= end:
            if start <= month <= end:
                return True
        else:
            if month >= start or month <= end:
                return True
    return False

def get_best_time_message(season_str, travel_month=None):
    if travel_month is None:
        travel_month = datetime.now().month

    ranges = parse_season_ranges(season_str)
    if not ranges:
        return f"Best time to visit: {season_str}"

    if is_month_in_range(travel_month, ranges):
        return f"Great timing! This falls within the best season ({season_str})"
    else:
        return f"Note: Best time to visit is {season_str}. Your selected month may not be ideal."

def generate_explanation(row, days, per_person_budget, interests, travel_month=None):
    reasons = []

    if row["content_score_norm"] >= 0.7:
        reasons.append(f"Strong match for your interest in {', '.join(interests)}")
    elif row["content_score_norm"] >= 0.4:
        reasons.append(f"Decent match for {', '.join(interests)}")

    day_diff = abs(row["duration_days"] - days)
    if day_diff == 0:
        reasons.append(f"Perfectly fits your {days}-day trip")
    elif day_diff <= 1:
        reasons.append(f"Close fit for your {days}-day trip")

    if row["budget_min"] <= per_person_budget <= row["budget_max"]:
        reasons.append("Fits well within your estimated budget")
    elif row["budget_min"] <= per_person_budget:
        reasons.append("Within your budget range")

    if row["rating"] >= 4.5:
        reasons.append(f"Highly rated by travelers ({row['rating']}stars)")
    elif row["rating"] >= 4.0:
        reasons.append(f"Well rated by travelers ({row['rating']}stars)")

    if row["crowd_level"] == "Low":
        reasons.append("A peaceful, less-crowded spot")
    elif row["crowd_level"] == "Medium":
        reasons.append("Moderately popular — not too crowded")
    elif row["popularity_score"] >= 85:
        reasons.append("One of the most popular destinations for this type of trip")

    if row["safety_level"] == "High":
        reasons.append("Rated as a safe destination for travelers")

    reasons.append(get_best_time_message(row["season"], travel_month))

    return reasons

def generate_budget_breakdown(total_budget, distance_km, days, destination_type):
    travel_cost = round(float(distance_km) * 2 * 1.5, 2)

    remaining_budget = max(total_budget - travel_cost, 0)

    stay = remaining_budget * 0.40
    food = remaining_budget * 0.30
    activities = remaining_budget * 0.20
    emergency = remaining_budget * 0.10

    return {
        "Travel": travel_cost,
        "Stay": round(stay, 2),
        "Food": round(food, 2),
        "Activities": round(activities, 2),
        "Emergency": round(emergency, 2)
    }

def recommend_by_input(
    budget,
    origin_lat,
    origin_lon,
    days,
    members,
    interests,
    max_distance_km=None,
    day_tolerance=3,
    top_n=3,
    hidden_gems_only=False,
    travel_month=None,
    prioritize_safety=False,
    avoid_interests=None,
    apply_crowd_filter=True
):

    query_text = preprocess_text(" ".join(interests))
    print("TFIDF TYPE:", type(tfidf))
    print("TFIDF FITTED:", hasattr(tfidf, "vocabulary_"))
    print("TFIDF MATRIX SHAPE:", tfidf_matrix.shape)
    query_vec = tfidf.transform([query_text])

    sim_scores = cosine_similarity(
        query_vec,
        tfidf_matrix
    ).flatten()

    data = df.copy()
    data["content_score"] = sim_scores

    data["female_safety_score"] = (
        pd.to_numeric(
            data["solo_female_safety_score"],
            errors="coerce"
        ).fillna(0) / 5
    )

    data["rating_score"] = (
        pd.to_numeric(
            data["rating"],
            errors="coerce"
        ).fillna(0) / 5
    )

    connectivity_text = (
        data["connectivity"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    data["connectivity_score"] = np.where(
        connectivity_text.str.contains(
            "airport|railway|rail|train|metro|bus",
            regex=True,
            na=False
        ),
        1.0,
        0.5
    )

    hotel_score = (
        data["top_5_hotels"]
        .fillna("")
        .astype(str)
        .str.len()
    )

    homestay_score = (
        data["homestay_options"]
        .fillna("")
        .astype(str)
        .str.len()
    )

    data["accommodation_score"] = np.where(
        (hotel_score > 10) | (homestay_score > 10),
        1.0,
        0.5
    )

    if avoid_interests:

        avoid_text = preprocess_text(
            " ".join(avoid_interests)
        )

        avoid_vec = tfidf.transform([avoid_text])

        avoid_sims = cosine_similarity(
            avoid_vec,
            tfidf_matrix
        ).flatten()

        data["avoid_score"] = avoid_sims

    else:

        data["avoid_score"] = 0.0

    data["distance_km"] = data.apply(
        lambda r: haversine(
            origin_lat,
            origin_lon,
            r["latitude"],
            r["longitude"]
        ),
        axis=1
    )

    if max_distance_km is not None:

        data = data[
            data["distance_km"] <= max_distance_km
        ]

    per_person_budget = budget / members

    data = data[
        data["budget_min"] <= per_person_budget
    ]

    data = data[
        (data["duration_days"] - days).abs()
        <= day_tolerance
    ]

    if data.empty:

        print(
            "No matches found for your search criteria. "
            "Try increasing budget, distance, or day range."
        )

        return pd.DataFrame()

    if hidden_gems_only:

        data = data[
            data["crowd_level"].isin(
                ["Low", "Medium"]
            )
        ]

        if data.empty:

            print(
                "No hidden gems found for your criteria."
            )

            return pd.DataFrame()

    if prioritize_safety:

        safe_data = data[
            data["safety_level"] == "High"
        ]

        if not safe_data.empty:

            data = safe_data

    if avoid_interests:

        low_avoid_data = data[
            data["avoid_score"] < 0.25
        ]

        if not low_avoid_data.empty:

            data = low_avoid_data

    max_content = data["content_score"].max()

    if max_content > 0:

        data["content_score_norm"] = (
            data["content_score"] / max_content
        )

    else:

        data["content_score_norm"] = 0

    interest_pts = (
        data["content_score_norm"] * 55
    )

    budget_fit = (
        (data["budget_min"] <= per_person_budget)
        &
        (data["budget_max"] >= per_person_budget)
    ).astype(float)

    budget_pts = budget_fit * 10

    day_diff = (
        data["duration_days"] - days
    ).abs()

    day_score = np.where(
        day_diff == 0,
        1.0,
        np.where(
            day_diff == 1,
            0.8,
            np.where(
                day_diff <= 3,
                0.4,
                0.0
            )
        )
    )

    duration_pts = (
        pd.Series(
            day_score,
            index=data.index
        ) * 15
    )

    grp = group_label(members)

    style_pts = (
        data["trip_type"]
        .fillna("")
        .str.contains(
            grp,
            case=False,
            na=False
        )
        .astype(float)
        * 5
    )

    max_distance = data["distance_km"].max()

    if max_distance > 0:

        dist_score = (
            1 -
            (
                data["distance_km"]
                / max_distance
            ).clip(0, 1)
        )

    else:

        dist_score = pd.Series(
            1.0,
            index=data.index
        )

    distance_pts = dist_score * 5

    rating_pts = (
        data["rating"]
        .fillna(0)
        / 5
    ) * 2.5

    popularity_pts = (
        data["popularity_score"]
        .fillna(0)
        / 100
    ) * 2.5

    general_safety = (
        data["safety_level"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    general_safety_score = np.select(
        [
            general_safety == "high",
            general_safety == "medium"
        ],
        [
            1.0,
            0.6
        ],
        default=0.3
    )

    female_safety_score = (
        data["female_safety_score"]
    )

    combined_safety_score = (
        general_safety_score * 0.5
        +
        female_safety_score * 0.5
    )

    safety_pts = (
        combined_safety_score * 5
    )

    connectivity_pts = (
        data["connectivity_score"] * 5
    )

    accommodation_pts = (
        data["accommodation_score"] * 5
    )

    avoid_penalty_pts = (
        -(data["avoid_score"] * 40)
    )

    scores = (
        interest_pts
        + budget_pts
        + duration_pts
        + style_pts
        + distance_pts
        + rating_pts
        + popularity_pts
        + safety_pts
        + connectivity_pts
        + accommodation_pts
        + avoid_penalty_pts
    )

    if hidden_gems_only:

        hg_score = calculate_hidden_gem_score(
            data
        )

        max_hg = hg_score.max()

        if max_hg > 0:

            hg_score_norm = (
                hg_score / max_hg
            )

        else:

            hg_score_norm = 0

        hg_score_norm = (
            hg_score_norm
            *
            (data["content_score_norm"] >= 0.1)
            .astype(float)
        )

        hidden_gem_pts = (
            hg_score_norm * 30
        )

        scores += hidden_gem_pts

    else:

        hidden_gem_pts = pd.Series(
            0.0,
            index=data.index
        )

    if hidden_gems_only:

        MAX_POSSIBLE = 135

    else:

        MAX_POSSIBLE = 110

    data["match_percent"] = (
        scores
        / MAX_POSSIBLE
        * 100
    ).clip(0, 100).round(1)

    def build_breakdown(idx):

        return {

            "Interest Match":
                round(
                    interest_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Budget Fit":
                round(
                    budget_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Duration Fit":
                round(
                    duration_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Travel Style":
                round(
                    style_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Distance":
                round(
                    distance_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Rating":
                round(
                    rating_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Popularity":
                round(
                    popularity_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Safety":
                round(
                    safety_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Connectivity":
                round(
                    connectivity_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Accommodation":
                round(
                    accommodation_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Hidden Gem":
                round(
                    hidden_gem_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                ),

            "Avoided Interest Penalty":
                round(
                    avoid_penalty_pts[idx]
                    / MAX_POSSIBLE * 100,
                    1
                )
        }

    data["score_breakdown"] = [
        build_breakdown(idx)
        for idx in data.index
    ]

    data["why_this_place"] = data.apply(

        lambda row: generate_explanation(
            row,
            days,
            per_person_budget,
            interests,
            travel_month
        ),

        axis=1
    )

    data["budget_breakdown"] = data.apply(

        lambda row: generate_budget_breakdown(
            per_person_budget,
            row["distance_km"],
            days,
            row["destination_type"]
        ),

        axis=1
    )

    cols = [

        "destination",
        "state",
        "destination_type",

        "budget_min",
        "budget_max",

        "duration_days",
        "distance_km",

        "rating",
        "popularity_score",
        "crowd_level",

        "season",
        "safety_level",
        "solo_female_safety_score",

        "activities",
        "top_10_activities",

        "attractions",
        "nearby_sightseeing",

        "accommodation_type",
        "top_5_hotels",
        "homestay_options",

        "transport",
        "connectivity",

        "day_wise_plan",

        "match_percent",
        "score_breakdown",
        "why_this_place",
        "budget_breakdown"
    ]

    return (
        data
        .sort_values(
            "match_percent",
            ascending=False
        )
        [cols]
        .head(top_n)
    )

def recommend_both(budget, origin_lat, origin_lon, days, members, interests,
                    max_distance_km=None, day_tolerance=3, top_n=3):
    """
    Returns two result sets for the same budget and criteria:
    1. Normal top-N recommendations
    2. Hidden gems top-N recommendations
    """
    print("Popular Picks:")
    normal_results = recommend_by_input(
        budget=budget, origin_lat=origin_lat, origin_lon=origin_lon,
        days=days, members=members, interests=interests,
        max_distance_km=max_distance_km, day_tolerance=day_tolerance,
        top_n=top_n, hidden_gems_only=False
    )

    print("\nHidden Gems:")
    hidden_results = recommend_by_input(
        budget=budget, origin_lat=origin_lat, origin_lon=origin_lon,
        days=days, members=members, interests=interests,
        max_distance_km=max_distance_km, day_tolerance=day_tolerance,
        top_n=top_n, hidden_gems_only=True
    )

    return normal_results, hidden_results

def compare_destinations(name1, name2):
    """
    Compares two destinations side by side.
    """
    d1 = df[df["destination"].str.lower() == name1.lower()]
    d2 = df[df["destination"].str.lower() == name2.lower()]

    if d1.empty:
        print(f"'{name1}' not found in database.")
        return
    if d2.empty:
        print(f"'{name2}' not found in database.")
        return

    d1 = d1.iloc[0]
    d2 = d2.iloc[0]

    comparison = pd.DataFrame({
        name1: [
            d1["state"], d1["destination_type"], f"INR {d1['budget_min']}-INR {d1['budget_max']}",
            f"{d1['duration_days']} days", d1["rating"], d1["popularity_score"],
            d1["crowd_level"], d1["season"]
        ],
        name2: [
            d2["state"], d2["destination_type"], f"INR {d2['budget_min']}-INR {d2['budget_max']}",
            f"{d2['duration_days']} days", d2["rating"], d2["popularity_score"],
            d2["crowd_level"], d2["season"]
        ]
    }, index=["State", "Type", "Budget Range", "Ideal Duration", "Rating",
              "Popularity Score", "Crowd Level", "Best Season"])

    verdict = []
    if d1["rating"] > d2["rating"]:
        verdict.append(f"{name1} has a higher rating ({d1['rating']}stars vs {d2['rating']}stars)")
    elif d2["rating"] > d1["rating"]:
        verdict.append(f"{name2} has a higher rating ({d2['rating']}stars vs {d1['rating']}stars)")

    if d1["budget_min"] < d2["budget_min"]:
        verdict.append(f"{name1} is more budget-friendly")
    elif d2["budget_min"] < d1["budget_min"]:
        verdict.append(f"{name2} is more budget-friendly")

    crowd_rank = {"Low": 0, "Medium": 1, "High": 2}
    if crowd_rank.get(d1["crowd_level"], 1) < crowd_rank.get(d2["crowd_level"], 1):
        verdict.append(f"{name1} is less crowded")
    elif crowd_rank.get(d2["crowd_level"], 1) < crowd_rank.get(d1["crowd_level"], 1):
        verdict.append(f"{name2} is less crowded")

    adventure_types = ["Adventure", "Wildlife", "Hill Station"]
    trade_offs = {}

    if d1["budget_min"] < d2["budget_min"]:
        trade_offs["Best for Budget"] = name1
    elif d2["budget_min"] < d1["budget_min"]:
        trade_offs["Best for Budget"] = name2
    else:
        trade_offs["Best for Budget"] = "Tie"

    r1, r2 = crowd_rank.get(d1["crowd_level"], 1), crowd_rank.get(d2["crowd_level"], 1)
    if r1 < r2:
        trade_offs["Best for Peace/Low-crowd"] = name1
    elif r2 < r1:
        trade_offs["Best for Peace/Low-crowd"] = name2
    else:
        trade_offs["Best for Peace/Low-crowd"] = "Tie"

    d1_adv, d2_adv = d1["destination_type"] in adventure_types, d2["destination_type"] in adventure_types
    if d1_adv and not d2_adv:
        trade_offs["Best for Adventure"] = name1
    elif d2_adv and not d1_adv:
        trade_offs["Best for Adventure"] = name2
    elif d1["popularity_score"] > d2["popularity_score"]:
        trade_offs["Best for Adventure"] = name1
    elif d2["popularity_score"] > d1["popularity_score"]:
        trade_offs["Best for Adventure"] = name2
    else:
        trade_offs["Best for Adventure"] = "Tie"

    if d1["rating"] > d2["rating"]:
        trade_offs["Best Overall Rating"] = name1
    elif d2["rating"] > d1["rating"]:
        trade_offs["Best Overall Rating"] = name2
    else:
        trade_offs["Best Overall Rating"] = "Tie"

    return comparison, verdict, trade_offs

def squad_recommend(
    members_profiles,
    origin_lat,
    origin_lon,
    days,
    max_distance_km=None,
    top_n=5,
    fairness_weight=0.5,
    min_interest_match=5.0,
    mode="consensus"
):
    """
    Improved Squad Sync

    mode:
        "consensus"  -> maximizes overall group satisfaction
        "compromise" -> reduces the chance of one member receiving a very low score

    Returns:
        destination
        squad_score
        avg_match
        fairness_gap
        min_member_score
        consensus_score
        per_member_scores
        interest_conflict
        member_details
    """

    if not members_profiles:
        return pd.DataFrame()

    for profile in members_profiles:
        if not profile.get("name"):
            raise ValueError("Every squad member must have a name.")

        if profile.get("budget", 0) <= 0:
            raise ValueError(
                f"Invalid budget for {profile['name']}"
            )

    per_member_results = {}

    for profile in members_profiles:

        result = recommend_by_input(
            budget=profile["budget"],
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            days=days,
            members=1,
            interests=profile.get("interests", []),
            avoid_interests=profile.get("avoid_interests", []),
            max_distance_km=max_distance_km,
            top_n=len(df),
            apply_crowd_filter=False,
        )

        if not result.empty:
            per_member_results[profile["name"]] = result.set_index("destination")
        else:
            per_member_results[profile["name"]] = pd.DataFrame()

    valid_sets = [
        set(r.index)
        for r in per_member_results.values()
        if not r.empty
    ]

    if not valid_sets:
        return pd.DataFrame()

    common_destinations = set.intersection(*valid_sets)

    if not common_destinations:
        return pd.DataFrame()

    rows = []

    for dest in common_destinations:

        scores = {}
        interest_matches = {}

        member_details = {}

        for name, r in per_member_results.items():

            if dest not in r.index:
                continue

            score = float(r.loc[dest, "match_percent"])

            breakdown = r.loc[dest, "score_breakdown"]

            interest_score = float(
                breakdown.get("Interest Match", 0)
            )

            scores[name] = score
            interest_matches[name] = interest_score

            profile = next(
                p for p in members_profiles
                if p["name"] == name
            )

            reasons = []

            if score >= 80:
                reasons.append("Strong overall match")
            elif score >= 65:
                reasons.append("Good overall match")
            else:
                reasons.append("Lower overall match")

            if interest_score >= 70:
                reasons.append("Interests align well")
            elif interest_score < 40:
                reasons.append("Interest mismatch")

            member_details[name] = {
                "score": round(score, 1),
                "interest_score": round(interest_score, 1),
                "reasons": reasons
            }

        if not interest_matches:
            continue

        if min(interest_matches.values()) < min_interest_match:
            continue

        avg_score = sum(scores.values()) / len(scores)

        min_score = min(scores.values())
        max_score = max(scores.values())

        fairness_gap = max_score - min_score

        interest_gap = (
            max(interest_matches.values())
            - min(interest_matches.values())
        )

        if interest_gap <= 15:
            interest_conflict = "Low"
        elif interest_gap <= 30:
            interest_conflict = "Medium"
        else:
            interest_conflict = "High"

        fairness_score = max(
            0,
            100 - fairness_gap
        )

        consensus_score = (
            avg_score * 0.50
            + fairness_score * 0.25
            + min_score * 0.25
        )

        if mode == "compromise":

            squad_score = (
                avg_score * 0.35
                + min_score * 0.40
                + fairness_score * 0.25
            )

        else:

            squad_score = (
                avg_score * (1 - fairness_weight)
                + fairness_score * fairness_weight
            )

        squad_score = round(
            max(0, min(100, squad_score)),
            1
        )

        # Individual squad score for each member
        if mode == "compromise":
            per_member_squad_scores = {
                name: round(
                    score * 0.35
                    + min_score * 0.40
                    + fairness_score * 0.25,
                    1
                )
                for name, score in scores.items()
            }
        else:
            per_member_squad_scores = {
                name: round(
                    score * (1 - fairness_weight)
                    + fairness_score * fairness_weight,
                    1
                )
                for name, score in scores.items()
            }

        rows.append({
            "destination": dest,
            "squad_score": squad_score,
            "avg_match": round(avg_score, 1),
            "fairness_gap": round(fairness_gap, 1),
            "fairness_score": round(fairness_score, 1),
            "min_member_score": round(min_score, 1),
            "consensus_score": round(consensus_score, 1),
            "interest_conflict": interest_conflict,
            "interest_gap": round(interest_gap, 1),
            "per_member_squad_scores": per_member_squad_scores,
            "member_details": member_details
        })

    return pd.DataFrame(rows).sort_values(
        "squad_score", ascending=False
    ).head(top_n)


def is_stack_worth_suggesting(best_single_match_percent, days, min_days=4, weak_match_threshold=65):
    """
    Suggest a trip stack only when:
      1. The trip is long enough (at least min_days days).
      2. The best single-destination match is below weak_match_threshold.
    """
    if days < min_days:
        return False
    if best_single_match_percent is None:
        return True
    return best_single_match_percent < weak_match_threshold

STACK_CANDIDATE_POOL_SIZE = 40
STACK_MAX_POSSIBLE = 100
MIN_STACK_DISTANCE_KM = 8

def suggest_trip_stack(budget, origin_lat, origin_lon, days, members, interests,
                        max_distance_km=None, max_stack_distance_km=150, min_days_per_stop=1,
                        top_n=3, avoid_interests=None, prioritize_safety=False, travel_month=None):
    """
    When the single-destination match is weak, combines two nearby destinations into a short
    multi-stop itinerary.
    Uses the global df, tfidf, and tfidf_matrix objects, consistent with recommend_by_input.
    """
    query_text = preprocess_text(" ".join(interests))
    query_vec = tfidf.transform([query_text])
    sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    data = df.copy()
    data["content_score"] = sim_scores

    if avoid_interests:
        avoid_text = preprocess_text(" ".join(avoid_interests))
        avoid_vec = tfidf.transform([avoid_text])
        data["avoid_score"] = cosine_similarity(avoid_vec, tfidf_matrix).flatten()
        data = data[data["avoid_score"] < 0.35]
        if data.empty:
            return []
    else:
        data["avoid_score"] = 0.0

    per_person_budget = budget / max(members, 1)
    avg_daily_budget = per_person_budget / max(days, 1)

    data = data[data["duration_days"] > 0]
    data["per_day_min"] = data["budget_min"] / data["duration_days"]
    data["per_day_max"] = data["budget_max"] / data["duration_days"]

    data = data[data["per_day_min"] * min_days_per_stop <= per_person_budget]
    if data.empty:
        return []

    data["distance_from_origin_km"] = data.apply(
        lambda r: haversine(origin_lat, origin_lon, r["latitude"], r["longitude"]), axis=1
    )
    if max_distance_km:
        data = data[data["distance_from_origin_km"] <= max_distance_km * 1.3]
    if data.empty:
        return []

    if prioritize_safety:
        safe_data = data[data["safety_level"] == "High"]
        if not safe_data.empty:
            data = safe_data

    max_content = data["content_score"].max()
    data["content_score_norm"] = data["content_score"] / max_content if max_content > 0 else 0

    afford_ratio = data["per_day_min"] / avg_daily_budget
    data["afford_score"] = (2 - afford_ratio).clip(lower=0, upper=1)

    data["_prelim_rank"] = (data["content_score_norm"] * 0.55 +
        (1 - (data["distance_from_origin_km"] / data["distance_from_origin_km"].max()).clip(0, 1)) * 0.20 +
        data["afford_score"] * 0.25)
    candidates = data.sort_values("_prelim_rank", ascending=False).head(STACK_CANDIDATE_POOL_SIZE)

    if len(candidates) < 2:
        return []

    records = candidates.to_dict("records")
    combos = []

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            a, b = records[i], records[j]

            dist_between = haversine(a["latitude"], a["longitude"], b["latitude"], b["longitude"])

            if dist_between > max_stack_distance_km or dist_between < MIN_STACK_DISTANCE_KM:
                continue

            total_ideal = a["duration_days"] + b["duration_days"]
            days_a = max(min_days_per_stop, round(days * a["duration_days"] / total_ideal))
            days_b = days - days_a
            if days_b < min_days_per_stop:
                days_b = min_days_per_stop
                days_a = days - days_b
            if days_a < min_days_per_stop:
                continue

            travel_cost = estimate_intercity_travel_cost(dist_between)
            cost_min = a["per_day_min"] * days_a + b["per_day_min"] * days_b + travel_cost
            cost_max = a["per_day_max"] * days_a + b["per_day_max"] * days_b + travel_cost
            if cost_min > per_person_budget:
                continue

            interest_pts = ((a["content_score_norm"] + b["content_score_norm"]) / 2) * 40
            budget_pts = 20 if per_person_budget >= cost_min else max(0, 20 * (per_person_budget / cost_min))
            proximity_score = 1 - (dist_between / max_stack_distance_km)
            proximity_pts = proximity_score * 15
            day_diff = abs(total_ideal - days)
            day_score = 1.0 if day_diff == 0 else 0.8 if day_diff == 1 else 0.4 if day_diff <= 3 else 0.0
            duration_pts = day_score * 15
            avg_rating = (a["rating"] + b["rating"]) / 2
            rating_pts = (avg_rating / 5) * 5
            safe_count = (a["safety_level"] == "High") + (b["safety_level"] == "High")
            safety_pts = (safe_count / 2) * 5

            score = interest_pts + budget_pts + proximity_pts + duration_pts + rating_pts + safety_pts
            combo_match_percent = round(min(100, max(0, score / STACK_MAX_POSSIBLE * 100)), 1)

            why = []
            if interest_pts / 40 >= 0.7:
                why.append(f"Both stops strongly match your interest in {', '.join(interests)}")
            if proximity_score >= 0.7:
                why.append(f"Very close together — only {dist_between:.0f} km apart, easy to combine")
            elif proximity_score >= 0.4:
                why.append(f"Reasonably close together ({dist_between:.0f} km apart)")
            if day_diff == 0:
                why.append(f"Combined stay perfectly fits your {days}-day trip")
            if cost_max <= per_person_budget:
                why.append("Comfortably fits within your budget")
            elif cost_min <= per_person_budget:
                why.append("Fits your budget if you keep costs on the lower side")
            if safe_count == 2:
                why.append("Both stops rated as safe destinations")
            why.append(f"Includes ~INR {travel_cost} for travel between the two stops")

            combos.append({
                "stops": [
                    {"destination": a["destination"], "state": a["state"], "days": days_a,
                     "distance_from_origin_km": round(a["distance_from_origin_km"]),
                     "budget_min": a["budget_min"], "budget_max": a["budget_max"],
                     "rating": a["rating"], "safety_level": a["safety_level"], "crowd_level": a["crowd_level"]},
                    {"destination": b["destination"], "state": b["state"], "days": days_b,
                     "distance_from_origin_km": round(b["distance_from_origin_km"]),
                     "budget_min": b["budget_min"], "budget_max": b["budget_max"],
                     "rating": b["rating"], "safety_level": b["safety_level"], "crowd_level": b["crowd_level"]},
                ],
                "total_days": days_a + days_b,
                "distance_between_stops_km": round(dist_between, 1),
                "intercity_travel_cost": travel_cost,
                "estimated_cost_min": round(cost_min),
                "estimated_cost_max": round(cost_max),
                "combo_match_percent": combo_match_percent,
                "why_this_combo": why,
            })

    if not combos:
        return []

    combos.sort(key=lambda c: c["combo_match_percent"], reverse=True)
    seen_anchor = set()
    diverse_combos = []
    for c in combos:
        anchor = frozenset(s["destination"] for s in c["stops"])
        if anchor in seen_anchor:
            continue
        seen_anchor.add(anchor)
        diverse_combos.append(c)
        if len(diverse_combos) >= top_n:
            break

    return diverse_combos

