# WOTB Tank Recommendation System

## Introduction

WOTB Tank Recommendation System helps World of Tanks Blitz players discover tanks that may suit their play history.
Enter a player nickname and server to receive ranked recommendations for tanks they have not played.

The application retrieves player and tank data from the [Wargaming API](https://developers.wargaming.net/).
It uses a player's all-time tank battles and wins together with tank characteristics to rank recommendations.

## Motivation

I built this project to make it easier for players to discover tanks that fit their preferences.
Instead of comparing specifications manually, the system learns patterns from player tank histories and considers characteristics such as firepower, armour and mobility.

## How to use

1. Enter a player nickname and select the Asia, EU or NA server.
2. Select **Find player and recommend**.
3. Review the summary of the player's all-time tank history while recommendations are generated.
4. Optionally filter recommendations by tank type, tier, nation and premium status, and choose how many to display.
5. Browse the ranked recommendations and compare their displayed specifications.

## How the model works

The model combines collaborative filtering with tank-characteristic similarity.

`collect_training_data.py` samples player accounts from the Wargaming API and saves their all-time tank battles and wins to `player_tank_history.csv`. By default, it collects 100 players per server. Run the collector and train the model before starting the app:

```bash
python collect_training_data.py
python model.py
streamlit run app.py
```

The PyTorch model learns tank embeddings from player histories. For a player using the app, the system builds a profile from their played tanks and ranks unplayed tanks by similarity to that profile.
It also compares tank characteristics after standardisation and principal component analysis (PCA), using Euclidean distance.
The final score combines the learned preference score (70%) and characteristic similarity (30%).

## Future work

- Find a better source of data, since Wargaming API is not updated with newly released tanks.
- Evaluate the performance of system by collecting feedback from real players.