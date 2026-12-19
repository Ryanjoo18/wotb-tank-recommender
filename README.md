# WOTB Tank Recommendation System

## Introduction

WOTB Tank Recommendation System helps World of Tanks Blitz players discover tanks with similar characteristics.
Select a tank to receive a ranked list of alternatives based on firepower, armour, mobility and other specifications.

The application retrieves tank data from the Wargaming API and uses a content-based recommendation model.
It compares tanks using standardised numerical features, principal component analysis (PCA) and Euclidean distance.
You can choose how many recommendations to display and exclude premium tanks.

## Motivation

I built this project to make it easier to find tanks that resemble ones I already enjoy playing.
Tanks can differ substantially in their armour, guns and mobility, even within the same tier or class.
Rather than comparing specifications manually, I wanted to explore whether a simple unsupervised model could identify similar vehicles from their characteristics.

## How to use

1. Select a tank from the sidebar.
2. Choose how many recommendations to generate.
3. Optionally select **Exclude premium tanks**.
4. Browse the ranked recommendations and compare their displayed specifications with the selected tank.

## How the model works

The system is a content-based nearest-neighbour recommender.

Tank data is retrieved from [Wargaming API](https://developers.wargaming.net/).
After standardisation and dimensionality reduction, similarity is measured using Euclidean distances from the selected tank in the PCA-transformed feature space.
Then rank other tanks from smallest to largest distance.

## Future work

- Find a better source of data, since Wargaming API is not updated with newly released tanks.
- Integrate player data from the Wargaming API to incorporate individual play history (e.g. tanks played in the last 30 days) and preferences.
- Evaluate the performance of system by collecting feedback from real players.