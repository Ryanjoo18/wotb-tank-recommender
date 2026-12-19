import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

APPLICATION_ID = st.secrets["APPLICATION_ID"]

API_URL = "https://api.wotblitz.asia/wotb/encyclopedia/vehicles/"

features = [
    "tier",
    "hp",
    "avg_damage",
    "avg_penetration",
    "aim_time",
    "dispersion",
    "gun_elevation",
    "gun_depression",
    "is_autoloader",
    "clip_capacity",
    "clip_reload_time",
    "hull_armor_front",
    "hull_armor_side",
    "turret_armor_front",
    "turret_armor_side",
    "speed_forward",
    "speed_backward",
    "power_to_weight",
    "hull_traverse",
    "turret_traverse",
    "view_range",
]

# extract tank features from the Wargaming API response
def extract_tank_features(tanks):
    rows = []

    for tank_id, tank in tanks.items():
        profile = tank.get("default_profile") or {}
        gun = profile.get("gun") or {}
        turret = profile.get("turret") or {}
        engine = profile.get("engine") or {}
        suspension = profile.get("suspension") or {}
        armor = profile.get("armor") or {}
        hull_armor = armor.get("hull") or {}
        turret_armor = armor.get("turret") or {}
        shells = profile.get("shells") or []
        weight = profile.get("weight")
        engine_power = engine.get("power")
        power_to_weight = engine_power / weight if weight and engine_power is not None else np.nan
        standard_shell = next((shell for shell in shells if shell and shell.get("damage") is not None and shell.get("penetration") is not None), {}) # use the first listed ammunition type as the representative shell
        avg_damage = standard_shell.get("damage", np.nan)
        avg_penetration = standard_shell.get("penetration", np.nan)

        rows.append(
            {
                "name": tank.get("name"),
                "nation": tank.get("nation"),
                "type": tank.get("type"),
                "tier": tank.get("tier"),
                "is_premium": tank.get("is_premium"),
                "image_preview": (tank.get("images") or {}).get("preview"),
                "image_normal": (tank.get("images") or {}).get("normal"),
                "hp": profile.get("hp"),
                "speed_forward": profile.get("speed_forward"),
                "speed_backward": profile.get("speed_backward"),
                "weight": weight,
                "hull_armor_front": hull_armor.get("front"),
                "hull_armor_rear": hull_armor.get("rear"),
                "hull_armor_side": hull_armor.get("sides"),
                "turret_armor_front": turret_armor.get("front"),
                "turret_armor_rear": turret_armor.get("rear"),
                "turret_armor_side": turret_armor.get("sides"),
                "engine_power": engine_power,
                "aim_time": gun.get("aim_time"),
                "caliber": gun.get("caliber"),
                "clip_capacity": gun.get("clip_capacity"),
                "clip_reload_time": gun.get("clip_reload_time"),
                "gun_depression": gun.get("move_down_arc"),
                "gun_elevation": gun.get("move_up_arc"),
                "dispersion": gun.get("dispersion"),
                "fire_rate": gun.get("fire_rate"),
                "reload_time": gun.get("reload_time"),
                "hull_traverse": suspension.get("traverse_speed"),
                "turret_traverse": turret.get("traverse_speed"),
                "view_range": turret.get("view_range"),
                "power_to_weight": power_to_weight,
                "avg_damage": avg_damage,
                "avg_penetration": avg_penetration,
            }
        )

    return pd.DataFrame(rows)

# add derived features
def add_features(df):
    df = df.copy()

    numerical_columns = [column for column in features + ["fire_rate", "reload_time"] if column in df.columns and column != "is_autoloader"]
    df[numerical_columns] = df[numerical_columns].apply(pd.to_numeric, errors="coerce")
    df[numerical_columns] = df[numerical_columns].replace([np.inf, -np.inf], np.nan)
    df["is_autoloader"] = (df["clip_capacity"] > 1).astype(int)
    df["clip_capacity"] = df["clip_capacity"].fillna(1).clip(lower=1)
    df.loc[df["is_autoloader"] == 0, "clip_reload_time"] = 0
    df["hull_armor_avg"] = df[["hull_armor_front", "hull_armor_side", "hull_armor_rear"]].mean(axis=1)
    df["turret_armor_avg"] = df[["turret_armor_front", "turret_armor_side", "turret_armor_rear"]].mean(axis=1)
    df["burst_damage"] = df["avg_damage"] * df["clip_capacity"]
    df["gun_handling"] = (1 / (df["aim_time"] * df["dispersion"])).replace([np.inf, -np.inf], np.nan)

    return df

# retrieve tank data from API
def load_tank_data():
    if not APPLICATION_ID:
        raise ValueError("API key is not configured. Add API key to Streamlit secrets.")

    params = {
        "application_id": APPLICATION_ID,
        "language": "en",
    }

    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    tanks = data.get("data")

    if not tanks:
        raise ValueError("Wargaming API returned no tank data.")

    tank_df = extract_tank_features(tanks)
    tank_df = add_features(tank_df)
    tank_df = tank_df.dropna(subset=["name"]).reset_index(drop=True)

    return tank_df

# standardise tank features, retain principal components
@st.cache_data(show_spinner=False)
def prepare_feature_matrix(tank_df):
    feature_data = tank_df[features].copy().replace([np.inf, -np.inf], np.nan)
    feature_data = feature_data.fillna(feature_data.median()).fillna(0)
    scaler = StandardScaler()
    feature_matrix = scaler.fit_transform(feature_data)
    if len(feature_matrix) < 2 or not np.any(np.var(feature_matrix, axis=0) > 0):
        return feature_matrix
    pca = PCA(n_components=0.95, svd_solver="full")
    return pca.fit_transform(feature_matrix)

# find tanks that are most similar to the selected tank
def recommend_tanks(tank_name,
                    tank_df,
                    number_of_recommendations=10,
                    exclude_premium=False):

    # try to match tank name exactly; if fails, do partial matching
    exact_matches = tank_df[tank_df["name"].str.lower() == tank_name.lower()]

    if exact_matches.empty:
        matches = tank_df[tank_df["name"].str.contains(tank_name, case=False, na=False, regex=False)]
    else:
        matches = exact_matches

    if matches.empty:
        return None, pd.DataFrame()

    selected_index = tank_df.index.get_loc(matches.index[0])
    matched_name = tank_df.iloc[selected_index]["name"]

    # compute Euclidean distances in the PCA-transformed feature space
    feature_matrix = prepare_feature_matrix(tank_df)
    distances = np.linalg.norm(feature_matrix - feature_matrix[selected_index], axis=1)

    # sort tanks by distance in ascending order
    ranked_indices = np.argsort(distances, kind="stable")

    # remove the selected tank from the recommendations
    ranked_indices = [index for index in ranked_indices if index != selected_index]

    # optionally remove premium tanks from the recommendations
    if exclude_premium:
        ranked_indices = [index for index in ranked_indices if tank_df.iloc[index]["is_premium"] == 0]

    # keep only the requested number of recommendations
    ranked_indices = ranked_indices[:number_of_recommendations]

    recommendations = tank_df.iloc[ranked_indices].copy()

    return matched_name, recommendations