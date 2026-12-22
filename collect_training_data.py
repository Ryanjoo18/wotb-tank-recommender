import argparse
import os
import random
import string
import time

import pandas as pd
import requests


SERVER_URLS = {
    "asia": "https://api.wotblitz.asia/wotb/",
    "eu": "https://api.wotblitz.eu/wotb/",
    "na": "https://api.wotblitz.com/wotb/",
}
PREFIX_CHARACTERS = string.ascii_lowercase + string.digits


def get_application_id():
    application_id = os.getenv("WOTB_APPLICATION_ID") or os.getenv("APPLICATION_ID")
    if not application_id:
        try:
            import streamlit as st
            application_id = st.secrets.get("APPLICATION_ID")
        except Exception:
            application_id = None
    if not application_id:
        raise ValueError("Set WOTB_APPLICATION_ID or APPLICATION_ID before running the collector.")
    return application_id


def api_get(url, params):
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    result = response.json()
    if result.get("status") != "ok":
        message = result.get("error", {}).get("message", "Wargaming API request failed.")
        raise ValueError(message)
    return result.get("data") or []


def sample_account(server, application_id, selected_ids, attempted_ids, rng):
    base_url = SERVER_URLS[server]
    for _ in range(5000):
        prefix = "".join(rng.choices(PREFIX_CHARACTERS, k=3))
        matches = api_get(base_url + "account/list/", {
            "application_id": application_id,
            "search": prefix,
            "type": "startswith",
            "fields": "account_id,nickname",
            "limit": 100,
        })
        candidates = [account for account in matches
                      if int(account["account_id"]) not in attempted_ids]
        if not candidates:
            continue
        account = rng.choice(candidates)
        account_id = int(account["account_id"])
        attempted_ids.add(account_id)
        if account_id in selected_ids:
            continue
        selected_ids.add(account_id)
        return account
    raise RuntimeError(f"Could not find another player on {server.upper()} after many prefix searches.")


def load_tank_history(server, account_id, application_id):
    data = api_get(SERVER_URLS[server] + "tanks/stats/", {
        "application_id": application_id,
        "account_id": account_id,
        "fields": "tank_id,all.battles,all.wins",
    })
    tanks = (data.get(str(account_id)) or []) if isinstance(data, dict) else []
    return [{
        "tank_id": int(tank["tank_id"]),
        "battles": (tank.get("all") or {}).get("battles", 0),
        "wins": (tank.get("all") or {}).get("wins", 0),
    } for tank in tanks]


def collect_training_data(players_per_server=100, output_path="player_tank_history.csv", seed=None):
    application_id = get_application_id()
    rng = random.Random(seed)
    rows = []

    for server in SERVER_URLS:
        selected_ids = set()
        attempted_ids = set()
        collected = 0
        while collected < players_per_server:
            account = sample_account(server, application_id, selected_ids, attempted_ids, rng)
            account_id = int(account["account_id"])
            try:
                tanks = load_tank_history(server, account_id, application_id)
            except (requests.RequestException, ValueError) as error:
                print(f"Skipping {account['nickname']} on {server.upper()}: {error}")
                continue
            if not tanks:
                print(f"Skipping {account['nickname']} on {server.upper()}: no tank history returned.")
                continue
            player_key = f"{server}:{account_id}"
            rows.extend({
                "account_id": player_key,
                "server": server,
                "nickname": account["nickname"],
                **tank,
            } for tank in tanks)
            collected += 1
            print(f"{server.upper()}: collected {collected}/{players_per_server} players")
            time.sleep(0.1)

    history = pd.DataFrame(rows, columns=["account_id", "server", "nickname", "tank_id", "battles", "wins"])
    history.to_csv(output_path, index=False)
    print(f"Saved {len(history)} player-tank rows to {output_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect WoT Blitz player tank histories for offline training.")
    parser.add_argument("--players-per-server", type=int, default=100)
    parser.add_argument("--output", default="player_tank_history.csv")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.players_per_server < 1:
        parser.error("--players-per-server must be at least 1")
    collect_training_data(args.players_per_server, args.output, args.seed)
