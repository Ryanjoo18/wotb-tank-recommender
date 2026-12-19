import pandas as pd
import streamlit as st

from model import load_tank_data, recommend_tanks

st.set_page_config(
    page_title="WOTB Tank Recommendation System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Streamlit caching
@st.cache_data(ttl=3600)
def get_tank_data():
    return load_tank_data()

def format_stat(value, decimals=0, suffix=""):
    if pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}{suffix}"

def tank_details(tank):
    return {"Tier": format_stat(tank["tier"]), "Type": tank["type"], "Nation": tank["nation"].title(), "Premium": "Yes" if tank["is_premium"] else "No"}

def tank_stats(tank):
    return {"HP": format_stat(tank["hp"]), "Damage": format_stat(tank["avg_damage"]), "Penetration": format_stat(tank["avg_penetration"]), "Top speed": format_stat(tank["speed_forward"], 1, " km/h")}

def display_selected_tank(tank):
    st.subheader("Selected tank")

    with st.container(border=True):
        left, right = st.columns([1, 2], gap="large", vertical_alignment="center")

        with left:
            if pd.notna(tank["image_normal"]):
                st.image(tank["image_normal"], width="stretch")

        with right:
            st.markdown(f"### {tank['name']}")
            st.dataframe(pd.DataFrame([tank_details(tank)]), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame([tank_stats(tank)]), hide_index=True, width="stretch")

def display_recommendations(recommendations, selected_tank):
    # display recommendation cards
    for start in range(0, len(recommendations), 2):
        columns = st.columns(2, gap="medium")

        for column, offset in zip(columns, range(2)):
            index = start + offset
            if index >= len(recommendations):
                continue

            tank = recommendations.iloc[index]
            with column:
                with st.container(border=True):
                    st.markdown(f"**{index + 1}. {tank['name']}**")
                    image_col, info_col = st.columns([1, 2], gap="medium", vertical_alignment="center")
                    with image_col:
                        if pd.notna(tank["image_normal"]):
                            st.image(tank["image_normal"], width="stretch")
                    with info_col:
                        st.write(f"Tier: {format_stat(tank['tier'])}")
                        st.write(f"Type: {tank['type']}")
                        st.write(f"Nation: {tank['nation'].title()}")
                        hp_col, damage_col = st.columns(2)
                        with hp_col:
                            st.write(f"HP: {format_stat(tank['hp'])}")
                        with damage_col:
                            st.write(f"Damage: {format_stat(tank['avg_damage'])}")
                        penetration_col, speed_col = st.columns(2)
                        with penetration_col:
                            st.write(f"Penetration: {format_stat(tank['avg_penetration'])}")
                        with speed_col:
                            st.write(f"Speed: {format_stat(tank['speed_forward'], 1, ' km/h')}")

def main():
    st.title("WOTB Tank Recommendation System")

    try:
        with st.spinner("Loading tank data..."):
            tank_df = get_tank_data()

    except Exception as error:
        st.error("Unable to load the tank recommendation system.")
        st.exception(error)
        st.stop()

    # sidebar
    st.sidebar.header("Search settings")
    tank_names = sorted(tank_df["name"].dropna().unique())
    selected_tank = st.sidebar.selectbox("Tank", options=tank_names)
    number_of_recommendations = st.sidebar.slider("Number of recommendations", min_value=1, max_value=20, value=10)
    exclude_premium = st.sidebar.checkbox("Exclude premium tanks", value=False)

    # selected tank
    selected_tank_data = tank_df[tank_df["name"] == selected_tank].iloc[0]
    display_selected_tank(selected_tank_data)

    # recommendations
    matched_name, recommendations = recommend_tanks(tank_name=selected_tank,
                                                    tank_df=tank_df,
                                                    number_of_recommendations=number_of_recommendations,
                                                    exclude_premium=exclude_premium
                                                    )

    if recommendations.empty:
        st.warning("No recommendations were found.")
        return

    st.subheader("Similar tanks")
    display_recommendations(recommendations, selected_tank_data)

if __name__ == "__main__":
    main()