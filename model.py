import numpy as np
import pandas as pd
import requests
import os
import streamlit as st
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

APPLICATION_ID = st.secrets["APPLICATION_ID"]
API_URL = "https://api.wotblitz.asia/wotb/"
SERVER_URLS = {
    "asia": "https://api.wotblitz.asia/wotb/",
    "eu": "https://api.wotblitz.eu/wotb/",
    "na": "https://api.wotblitz.com/wotb/",
}
MODEL_PATH = "tank_model.pt"

features = [
    "tier", "hp", "avg_damage", "avg_penetration", "aim_time", "dispersion",
    "gun_elevation", "gun_depression", "is_autoloader", "clip_capacity",
    "clip_reload_time", "hull_armor_front", "hull_armor_side", "turret_armor_front",
    "turret_armor_side", "speed_forward", "speed_backward", "power_to_weight",
    "hull_traverse", "turret_traverse", "view_range",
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
        shell = next((s for s in shells if s and s.get("damage") is not None and s.get("penetration") is not None), {})
        rows.append({
            "tank_id": int(tank_id), "name": tank.get("name"), "nation": tank.get("nation"),
            "type": tank.get("type"), "tier": tank.get("tier"),
            "is_premium": tank.get("is_premium"),
            "image_preview": (tank.get("images") or {}).get("preview"),
            "image_normal": (tank.get("images") or {}).get("normal"),
            "hp": profile.get("hp"), "speed_forward": profile.get("speed_forward"),
            "speed_backward": profile.get("speed_backward"), "weight": weight,
            "hull_armor_front": hull_armor.get("front"), "hull_armor_rear": hull_armor.get("rear"),
            "hull_armor_side": hull_armor.get("sides"), "turret_armor_front": turret_armor.get("front"),
            "turret_armor_rear": turret_armor.get("rear"), "turret_armor_side": turret_armor.get("sides"),
            "engine_power": engine_power, "aim_time": gun.get("aim_time"),
            "caliber": gun.get("caliber"), "clip_capacity": gun.get("clip_capacity"),
            "clip_reload_time": gun.get("clip_reload_time"), "gun_depression": gun.get("move_down_arc"),
            "gun_elevation": gun.get("move_up_arc"), "dispersion": gun.get("dispersion"),
            "fire_rate": gun.get("fire_rate"), "reload_time": gun.get("reload_time"),
            "hull_traverse": suspension.get("traverse_speed"), "turret_traverse": turret.get("traverse_speed"),
            "view_range": turret.get("view_range"),
            "power_to_weight": engine_power / weight if weight and engine_power is not None else np.nan,
            "avg_damage": shell.get("damage", np.nan), "avg_penetration": shell.get("penetration", np.nan),
        })
    return pd.DataFrame(rows)

# add derived tank features
def add_features(df):
    df = df.copy()
    numeric = [column for column in features if column != "is_autoloader"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["is_autoloader"] = (df["clip_capacity"] > 1).astype(int)
    df["clip_capacity"] = df["clip_capacity"].fillna(1).clip(lower=1)
    df.loc[df["is_autoloader"] == 0, "clip_reload_time"] = 0
    return df

# fetch tank catalogue
@st.cache_data(ttl=3600)
def load_tank_data():
    response = requests.get(API_URL + "encyclopedia/vehicles/", params={
        "application_id": APPLICATION_ID, "language": "en",
    }, timeout=30)
    response.raise_for_status()
    tanks = response.json().get("data")
    if not tanks:
        raise ValueError("Wargaming API returned no tank data.")
    return add_features(extract_tank_features(tanks)).dropna(subset=["name"]).reset_index(drop=True)

# find a player's account ID by exact nickname
def resolve_account_id(nickname, server):
    nickname = nickname.strip()
    if not nickname:
        raise ValueError("Enter a player nickname.")
    response = requests.get(SERVER_URLS[server] + "account/list/", params={
        "application_id": APPLICATION_ID,
        "search": nickname,
        "type": "exact",
        "fields": "account_id,nickname",
    }, timeout=30)
    response.raise_for_status()
    result = response.json()
    if result.get("status") != "ok":
        raise ValueError(result.get("error", {}).get("message", "Player search failed."))
    matches = result.get("data", [])
    if not matches:
        raise ValueError("No player found with that nickname.")
    return int(matches[0]["account_id"]), matches[0]["nickname"]

# fetch one player's tank history
@st.cache_data(ttl=3600)
def load_player_tank_history(account_id, server):
    api_url = SERVER_URLS[server]
    response = requests.get(api_url + "tanks/stats/", params={
        "application_id": APPLICATION_ID,
        "account_id": int(account_id),
        "fields": "tank_id,all.battles,all.wins",
    }, timeout=30)
    response.raise_for_status()
    result = response.json()
    if result.get("status") != "ok":
        raise ValueError(result.get("error", {}).get("message", "Wargaming API request failed."))
    tanks = result.get("data", {}).get(str(account_id), [])
    return pd.DataFrame([{
        "tank_id": int(tank["tank_id"]),
        "battles": (tank.get("all") or {}).get("battles", 0),
        "wins": (tank.get("all") or {}).get("wins", 0),
    } for tank in tanks], columns=["tank_id", "battles", "wins"])

# learn tank embeddings from player histories
class PlayerTankModel(nn.Module):
    def __init__(self, number_of_players, number_of_tanks, embedding_size=16):
        super().__init__()
        self.player_embeddings = nn.Embedding(number_of_players, embedding_size)
        self.tank_embeddings = nn.Embedding(number_of_tanks, embedding_size)

    def forward(self, player_indices, tank_indices):
        return torch.sigmoid((self.player_embeddings(player_indices) * self.tank_embeddings(tank_indices)).sum(dim=1))

# train offline and save tank embeddings for the app
def train_model(history_path="player_tank_history.csv", epochs=200):
    history = pd.read_csv(history_path)
    required = {"account_id", "tank_id", "battles", "wins"}
    if not required.issubset(history.columns):
        raise ValueError(f"History CSV must contain: {', '.join(sorted(required))}")
    history = history.groupby(["account_id", "tank_id"], as_index=False)[["battles", "wins"]].sum()
    player_ids = sorted(history["account_id"].unique())
    tank_ids = sorted(load_tank_data()["tank_id"].unique())
    if len(player_ids) < 2:
        raise ValueError("Offline training needs histories from multiple players.")

    data = pd.MultiIndex.from_product([player_ids, tank_ids], names=["account_id", "tank_id"]).to_frame(index=False)
    data = data.merge(history, on=["account_id", "tank_id"], how="left")
    data[["battles", "wins"]] = data[["battles", "wins"]].fillna(0)
    data["win_rate"] = data["wins"].div(data["battles"].replace(0, np.nan)).fillna(0)
    data["play_frequency"] = np.log1p(data["battles"])
    maximum = data.groupby("account_id")["play_frequency"].transform("max").replace(0, 1)
    data["target"] = 0.7 * data["play_frequency"].div(maximum) + 0.3 * data["win_rate"]

    player_to_index = {value: index for index, value in enumerate(player_ids)}
    tank_to_index = {value: index for index, value in enumerate(tank_ids)}
    player_indices = torch.tensor(data["account_id"].map(player_to_index).to_numpy(), dtype=torch.long)
    tank_indices = torch.tensor(data["tank_id"].map(tank_to_index).to_numpy(), dtype=torch.long)
    targets = torch.tensor(data["target"].to_numpy(), dtype=torch.float32)

    torch.manual_seed(42)
    model = PlayerTankModel(len(player_ids), len(tank_ids))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    loss_function = nn.MSELoss()
    for _ in range(epochs):
        loss = loss_function(model(player_indices, tank_indices), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    torch.save({"tank_ids": [int(tank_id) for tank_id in tank_ids], "tank_embeddings": model.tank_embeddings.weight.detach().cpu()}, MODEL_PATH)

# prepare standardized tank features for content similarity
@st.cache_data(show_spinner=False)
def prepare_feature_matrix(tank_df):
    values = tank_df[features].copy().replace([np.inf, -np.inf], np.nan)
    values = values.fillna(values.median()).fillna(0)
    matrix = StandardScaler().fit_transform(values)
    if len(matrix) < 2 or not np.any(np.var(matrix, axis=0) > 0):
        return matrix
    return PCA(n_components=0.95, svd_solver="full").fit_transform(matrix)

# rank all unplayed tanks using player history and tank similarity
def recommend_tanks(account_id, history, tank_df):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Train the recommender first by running model.py with the history CSV.")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    tank_to_index = {int(tank_id): index for index, tank_id in enumerate(checkpoint["tank_ids"])}
    embeddings = checkpoint["tank_embeddings"].float()
    player_history = history[history["battles"] > 0].copy()
    player_history["tank_id"] = player_history["tank_id"].astype(int)
    player_history = player_history[player_history["tank_id"].isin(tank_to_index)]
    if player_history.empty:
        raise ValueError("No played tanks from this account are present in the trained model.")

    rates = player_history["wins"].div(player_history["battles"].replace(0, np.nan)).fillna(0)
    weights = np.log1p(player_history["battles"].to_numpy()) * (0.5 + rates.to_numpy())
    vectors = embeddings[[tank_to_index[tank_id] for tank_id in player_history["tank_id"]]]
    profile = (vectors * torch.tensor(weights, dtype=torch.float32)[:, None]).sum(dim=0) / weights.sum()
    profile = nn.functional.normalize(profile, dim=0)
    tank_vectors = nn.functional.normalize(embeddings, dim=1)
    collaborative = ((tank_vectors @ profile) + 1) / 2
    collaborative = {tank_id: float(collaborative[index]) for tank_id, index in tank_to_index.items()}

    played_ids = set(player_history["tank_id"])
    feature_matrix = prepare_feature_matrix(tank_df)
    tank_positions = {int(tank_id): index for index, tank_id in enumerate(tank_df["tank_id"])}
    played_positions = [tank_positions[tank_id] for tank_id in played_ids if tank_id in tank_positions]
    if not played_positions:
        raise ValueError("The player's played tanks are missing from the tank catalogue.")
    distances = np.linalg.norm(feature_matrix[:, None, :] - feature_matrix[played_positions][None, :, :], axis=2)
    content = np.exp(-distances.min(axis=1))
    content = (content - content.min()) / (content.max() - content.min() + 1e-8)

    recommendations = tank_df.copy()
    recommendations["content_score"] = content
    recommendations["collaborative_score"] = recommendations["tank_id"].map(collaborative).fillna(0.5)
    recommendations["recommendation_score"] = 0.7 * recommendations["collaborative_score"] + 0.3 * recommendations["content_score"]
    recommendations = recommendations[~recommendations["tank_id"].isin(played_ids)]
    return recommendations.sort_values("recommendation_score", ascending=False).reset_index(drop=True)

if __name__ == "__main__":
    train_model()
