import pandas as pd
import streamlit as st

from model import load_tank_data, load_player_tank_history, recommend_tanks, resolve_account_id

st.set_page_config(
    page_title="WOTB Tank Recommendation System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# display a statistic safely
def format_stat(value, decimals=0, suffix=""):
    if pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}{suffix}"

# summarize all-time tank history used to build the player profile
def summarize_player_history(history, tank_df):
    played = history[history["battles"] > 0].groupby("tank_id", as_index=False)[["battles", "wins"]].sum()
    battles = int(played["battles"].sum())
    wins = int(played["wins"].sum())
    names = tank_df.set_index("tank_id")["name"]
    top_tanks = played.sort_values("battles", ascending=False).head(3)
    top_tanks = [
        f"{names.get(row.tank_id, f'Tank {row.tank_id}')} ({int(row.battles):,} battles)"
        for row in top_tanks.itertuples()
    ]
    return {
        "tanks_played": len(played),
        "battles": battles,
        "win_rate": wins / battles if battles else 0,
        "top_tanks": top_tanks,
    }

# display the all-time player history summary
def display_player_summary(summary):
    st.caption("All-time tank stats used to build your player profile")
    columns = st.columns(3)
    columns[0].metric("Tanks played", f"{summary['tanks_played']:,}")
    columns[1].metric("Recorded battles", f"{summary['battles']:,}")
    columns[2].metric("Overall win rate", f"{summary['win_rate']:.2%}")
    if summary["top_tanks"]:
        st.caption("Most played: " + ", ".join(summary["top_tanks"]))

# display recommendations in tank cards
def display_recommendations(recommendations):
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
                        col1, col2 = st.columns([1, 2])
                        with col1:
                            st.write(f"HP: {format_stat(tank['hp'])}")
                            st.write(f"Damage: {format_stat(tank['avg_damage'])}")
                        with col2:
                            st.write(f"Penetration: {format_stat(tank['avg_penetration'])}")
                            st.write(f"Speed: {format_stat(tank['speed_forward'], 0, ' km/h')}")
                        st.caption(f"Match score: {tank['recommendation_score']:.3f}")

# load the tank catalogue
@st.cache_data(ttl=3600)
def get_tank_data():
    return load_tank_data()

def main():
    st.title("WOTB Tank Recommendation System")
    
    try:
        with st.spinner("Loading tank data..."):
            tank_df = get_tank_data()
    except Exception as error:
        st.error("Unable to load tank data.")
        st.exception(error)
        st.stop()

    st.sidebar.header("Recommendation settings")
    with st.sidebar.form("player_search"):
        nickname_text = st.text_input("Player nickname")
        server = st.selectbox("Server", ["asia", "eu", "na"])
        submitted = st.form_submit_button("Find player and recommend")
    tank_types = sorted(tank_df["type"].dropna().unique())
    tiers = sorted(tank_df["tier"].dropna().astype(int).unique())
    nations = sorted(tank_df["nation"].dropna().unique())
    selected_types = st.sidebar.multiselect("Tank type", tank_types, default=tank_types)
    selected_tiers = st.sidebar.multiselect("Tier", tiers, default=tiers)
    selected_nations = st.sidebar.multiselect("Nation", nations, default=nations)
    premium_filter = st.sidebar.selectbox("Premium status", ["All", "Tech tree only", "Premium only"])
    number_to_display = st.sidebar.slider("Number of recommendations", min_value=1, max_value=100, value=10)

    summary_placeholder = st.empty()
    if submitted:
        st.session_state.pop("recommendations", None)
        st.session_state.pop("recommendation_nickname", None)
        st.session_state.pop("player_summary", None)
        st.session_state.pop("summary_nickname", None)
        st.session_state.pop("summary_server", None)
        stage = "nickname lookup"
        try:
            with st.spinner("Loading player data..."):
                account_id, nickname = resolve_account_id(nickname_text, server)
                stage = "tank-history lookup"
                history = load_player_tank_history(account_id, server)
            summary = summarize_player_history(history, tank_df)
            st.session_state["player_summary"] = summary
            st.session_state["summary_nickname"] = nickname_text.strip().casefold()
            st.session_state["summary_server"] = server
            with summary_placeholder.container():
                st.subheader("Your tank history")
                display_player_summary(summary)
            stage = "recommendation ranking"
            with st.spinner("Generating recommendations..."):
                recommendations = recommend_tanks(account_id, history, tank_df)
            st.session_state["recommendations"] = recommendations
            st.session_state["recommendation_nickname"] = nickname_text.strip().casefold()
            st.session_state["resolved_nickname"] = nickname
            st.session_state["recommendation_server"] = server
        except Exception as error:
            st.error(f"{stage.capitalize()} failed: {error}")
    elif (st.session_state.get("summary_nickname") == nickname_text.strip().casefold()
            and st.session_state.get("summary_server") == server
            and st.session_state.get("player_summary") is not None):
        with summary_placeholder.container():
            st.subheader("Your tank history")
            display_player_summary(st.session_state["player_summary"])

    recommendations = st.session_state.get("recommendations")
    current_nickname = nickname_text.strip().casefold()
    if (recommendations is None
            or current_nickname != st.session_state.get("recommendation_nickname")
            or server != st.session_state.get("recommendation_server")):
        if (st.session_state.get("summary_nickname") != current_nickname
                or st.session_state.get("summary_server") != server):
            st.info("Enter your nickname and select Find player and recommend.")
        return

    # apply filters after the full ranked list is generated
    filtered = recommendations[
        recommendations["type"].isin(selected_types)
        & recommendations["tier"].isin(selected_tiers)
        & recommendations["nation"].isin(selected_nations)
    ]
    if premium_filter == "Tech tree only":
        filtered = filtered[~filtered["is_premium"].astype(bool)]
    elif premium_filter == "Premium only":
        filtered = filtered[filtered["is_premium"].astype(bool)]

    st.subheader(f"Recommendations for {st.session_state['resolved_nickname']} ({server.upper()})")
    if filtered.empty:
        st.warning("No tanks match these filters.")
        return
    display_recommendations(filtered.head(number_to_display).reset_index(drop=True))

if __name__ == "__main__":
    main()
