import streamlit as st
import pandas as pd
import numpy as np
import importlib
import tripziq_features
from geopy.geocoders import Nominatim

# Force Streamlit to reload the latest tripziq_features.py
importlib.reload(tripziq_features)


# Import all functions and global objects from tripziq_features.py
from tripziq_features import (
    df,
    recommend,
    recommend_by_input,
    recommend_both,
    compare_destinations,
    squad_recommend,
    suggest_trip_stack,
    is_stack_worth_suggesting
)

# -----------------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TripzIQ - AI Travel Planner",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# CUSTOM CSS
# -----------------------------------------------------------------------------
st.markdown("""
    <style>
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    .card {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .badge-blue { background-color: #0284c7; color: white; }
    .badge-green { background-color: #16a34a; color: white; }
    .badge-yellow { background-color: #d97706; color: white; }
    .badge-purple { background-color: #9333ea; color: white; }
    
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------------
st.markdown('<div class="main-title">✈️ TripzIQ Recommendation Platform</div>', unsafe_allow_html=True)
st.caption("AI-powered travel recommendations, squad planning, hidden gem discovery, and destination comparisons.")

# Main Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Smart Search & Filters", 
    "🔥 Popular vs Hidden Gems", 
    "🗺️ Multi-Stop Trip Stack", 
    "👥 Squad Sync (Group Planning)", 
    "⚔️ Destination Comparison"
])

# Extract dynamic interest list from activities/tags
available_interests = sorted(list(set([
    "Nature", "Adventure", "Heritage", "Beach", "Hill Station", "Trekking", 
    "Wildlife", "Relaxation", "Food", "Shopping", "Temple", "Culture", "Photography"
])))

DEFAULT_LAT = 28.6139  # Delhi Lat
DEFAULT_LON = 77.2090  # Delhi Lon


# Helper function to render destination card
def render_destination_card(row):
    st.markdown(f"""
    <div class="card">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <h2 style="margin:0; color:#38bdf8;">{row['destination']} <span style="font-size:1rem; color:#94a3b8;">({row['state']})</span></h2>
            <span class="badge badge-blue" style="font-size: 0.9rem;">{row['match_percent']}% Match</span>
        </div>
    <p style="margin-top: 6px; color:#cbd5e1;">
       <b>Type:</b> {row['destination_type']} | 
       <b>Duration:</b> {row['duration_days']} Days | 
       <b>Distance:</b> {round(row['distance_km'])} km
    </p>
        <div>
            <span class="badge badge-green">⭐ Rating: {row['rating']}/5</span>
            <span class="badge badge-purple">🛡️ Safety: {row['safety_level']}</span>
            <span class="badge badge-yellow">👥 Crowd: {row['crowd_level']}</span>
            <span class="badge badge-blue">🗓️ Season: {row['season']}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    exp = st.expander(f"📖 Details, Reasons & Budget Breakdown for {row['destination']}")
    with exp:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### 🎯 Why This Destination?")
            for reason in row['why_this_place']:
                st.write(f"- {reason}")
            
            st.markdown("##### 📍 Activities & Attractions")
            st.write(f"**Top Activities:** {row['top_10_activities']}")
            st.write(f"**Attractions:** {row['attractions']}")
            st.write(f"**Connectivity:** {row['connectivity']}")
            
        with c2:
            st.markdown("##### 💰 Budget Breakdown (Per Person)")
            if isinstance(row['budget_breakdown'], dict):
                b_df = pd.DataFrame(list(row['budget_breakdown'].items()), columns=["Category", "Estimated Cost (INR)"])
                st.dataframe(b_df, use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# TAB 1: SMART SEARCH & FILTERS
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("🎯 Custom Trip Search")
    
    # Simple Content Similarity Search Sub-section
    with st.expander("🔎 Quick Similarity Search (Search Similar to Destination Name)"):
        all_dests = sorted(df['destination'].dropna().unique().tolist())
        target_dest = st.selectbox("Select a destination you like:", all_dests)
        num_sim = st.slider("Number of recommendations:", 1, 10, 5)
        if st.button("Find Similar Places"):
            sim_results = recommend(target_dest, n=num_sim)
            if isinstance(sim_results, list):
                st.error("Destination not found.")
            else:
                st.write("### Destinations similar to " + target_dest + ":")
                for item in sim_results:
                    st.write(f"- {item}")

    st.markdown("---")
    col_in, col_out = st.columns([1, 2])
    
    with col_in:
        st.markdown("#### 🛠️ Filters")
        b_budget = st.number_input("Total Budget (INR)", min_value=1000, value=20000, step=1000)
        b_days = st.slider("Trip Duration (Days)", 1, 15, 4)
        b_members = st.number_input("Travelers Count", min_value=1, value=2)
        
        b_interests = st.multiselect("Interests", available_interests, default=["Nature", "Relaxation"])
        b_avoid = st.multiselect("Avoid Interests", available_interests, default=[])
        
        st.caption("Location Settings")

        starting_city = st.text_input(
            "Starting City",
            value="Hyderabad",
            placeholder="Enter any city"
        )

        b_max_dist = st.slider("Max Distance (KM)", 50, 3000, 1000)
        st.caption("Preferences")
        b_hidden = st.checkbox("Only Hidden Gems")
        b_safety = st.checkbox("Prioritize High Safety")
        b_month = st.selectbox("Travel Month (Optional)", [None] + list(range(1, 13)))
        
        btn_search = st.button("🚀 Search Destinations", type="primary", use_container_width=True)

    with col_out:
        if btn_search:
            with st.spinner("Finding best matches..."):
                geolocator = Nominatim(user_agent="TripzIQ")

                try:
                    location = geolocator.geocode(
                        f"{starting_city}, India",
                        timeout=10
                    )

                    if location is None:
                        st.error("City not found. Enter a valid city name.")
                        st.stop()

                    b_lat = location.latitude
                    b_lon = location.longitude
                    st.session_state["starting_city"] = starting_city
                    st.session_state["origin_lat"] = b_lat
                    st.session_state["origin_lon"] = b_lon

                except Exception as e:
                    st.error(f"Unable to find city: {e}")
                    st.stop()
                res = recommend_by_input(
                    budget=b_budget,
                    origin_lat=b_lat,
                    origin_lon=b_lon,
                    days=b_days,
                    members=b_members,
                    interests=b_interests,
                    avoid_interests=b_avoid,
                    max_distance_km=b_max_dist,
                    top_n=5,
                    hidden_gems_only=b_hidden,
                    prioritize_safety=b_safety,
                    travel_month=b_month
                )

            if res.empty:
                st.warning("No destinations found matching your criteria. Try loosening budget or distance constraints.")
            else:
                top_match = res.iloc[0]["match_percent"]
                if is_stack_worth_suggesting(top_match, b_days):
                    st.info("💡 Top single destination match is below 65%. Check the 'Multi-Stop Trip Stack' tab for multi-city recommendations!")
                
                st.markdown(f"### Top {len(res)} Recommended Places")
                for _, row in res.iterrows():
                    render_destination_card(row)


# -----------------------------------------------------------------------------
# TAB 2: POPULAR VS HIDDEN GEMS (recommend_both)
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("🔥 Popular Picks vs 💎 Hidden Gems Side-By-Side")
    
    col1, col2 = st.columns(2)
    with col1:
        p_budget = st.number_input("Budget (INR)", value=25000, key="pop_bud")
        p_days = st.slider("Days", 1, 10, 4, key="pop_days")
        p_members = st.number_input("Travelers", 1, 10, 2, key="pop_mem")
    with col2:
        p_interests = st.multiselect("Interests", available_interests, default=["Adventure", "Hill Station"], key="pop_int")
        p_max_dist = st.slider("Max Distance (KM)", 100, 3000, 1200, key="pop_dist")

    if st.button("Compare Popular vs Hidden Gems", type="primary"):
        with st.spinner("Fetching both popular picks and hidden gems..."):
            norm_res, hidd_res = recommend_both(
                budget=p_budget,
                origin_lat=st.session_state.get("origin_lat", 17.3850),
                origin_lon=st.session_state.get("origin_lon", 78.4867),
                days=p_days,
                members=p_members,
                interests=p_interests,
                max_distance_km=p_max_dist,
                top_n=3
            )

        c_pop, c_hid = st.columns(2)
        with c_pop:
            st.markdown("### 🔥 Popular Picks")
            if norm_res.empty:
                st.write("No popular options found.")
            else:
                for _, row in norm_res.iterrows():
                    render_destination_card(row)

        with c_hid:
            st.markdown("### 💎 Hidden Gems")
            if hidd_res.empty:
                st.write("No hidden gems found.")
            else:
                for _, row in hidd_res.iterrows():
                    render_destination_card(row)


# -----------------------------------------------------------------------------
# TAB 3: MULTI-STOP TRIP STACK (suggest_trip_stack)
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("🗺️ Multi-Stop Trip Stack Generator")
    st.caption("Combines two close destinations into a seamless itinerary for longer trips.")
    
    col_a, col_b = st.columns(2)
    with col_a:
        ts_budget = st.number_input("Total Budget (INR)", value=30000, key="ts_bud")
        ts_days = st.slider("Trip Duration (Min 4 Days)", 4, 15, 6, key="ts_days")
        ts_members = st.number_input("Travelers", 1, 10, 2, key="ts_mem")
    with col_b:
        ts_interests = st.multiselect("Interests", available_interests, default=["Nature", "Heritage"], key="ts_int")
        ts_max_dist = st.slider("Max Distance from Origin (KM)", 100, 3000, 1000, key="ts_dist")
        ts_max_stack_dist = st.slider("Max Distance Between Stops (KM)", 30, 300, 150, key="ts_stack_dist")

    if st.button("Generate Trip Stacks", type="primary"):
        with st.spinner("Finding best multi-destination combinations..."):
            stacks = suggest_trip_stack(
                budget=ts_budget,
                origin_lat=DEFAULT_LAT,
                origin_lon=DEFAULT_LON,
                days=ts_days,
                members=ts_members,
                interests=ts_interests,
                max_distance_km=ts_max_dist,
                max_stack_distance_km=ts_max_stack_dist,
                top_n=3
            )

        if not stacks:
            st.warning("No multi-stop trip stacks found with these settings. Try increasing max distance between stops or total budget.")
        else:
            for i, stack in enumerate(stacks):
                stops_title = " ➔ ".join([f"{s['destination']} ({s['days']} Days)" for s in stack["stops"]])
                st.markdown(f"### Option {i+1}: {stops_title}")
                st.write(f"**Match Score:** {stack['combo_match_percent']}% | **Intercity Distance:** {stack['distance_between_stops_km']} km | **Intercity Travel Cost:** ~INR {stack['intercity_travel_cost']}")
                st.write(f"**Estimated Cost:** INR {stack['estimated_cost_min']} - INR {stack['estimated_cost_max']}")
                
                st.markdown("**Why this combo works:**")
                for why in stack["why_this_combo"]:
                    st.write(f"- {why}")

                # Show breakdown of stops
                stops_df = pd.DataFrame(stack["stops"])
                st.dataframe(stops_df[["destination", "state", "days", "rating", "safety_level", "crowd_level"]], hide_index=True, use_container_width=True)
                st.markdown("---")


# -----------------------------------------------------------------------------
# TAB 4: SQUAD SYNC (squad_recommend)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("👥 Squad Sync: Multi-Member Group Travel Consensus")
    
    sq_members_cnt = st.number_input("Number of Squad Members", min_value=2, max_value=6, value=3)
    sq_days = st.slider("Squad Trip Days", 1, 10, 4, key="sq_days")
    sq_mode = st.radio("Squad Mode", ["consensus", "compromise"], help="Consensus maximizes average satisfaction; Compromise minimizes member discontent.")
    sq_fairness = st.slider("Fairness Weight", 0.0, 1.0, 0.5)

    squad_profiles = []
    cols = st.columns(sq_members_cnt)
    
    for idx, col in enumerate(cols):
        with col:
            st.markdown(f"#### Member {idx+1}")
            m_name = st.text_input(f"Name", value=f"Member_{idx+1}", key=f"sq_name_{idx}")
            m_bud = st.number_input(f"Budget (INR)", value=15000 + (idx * 3000), key=f"sq_bud_{idx}")
            m_int = st.multiselect(f"Interests", available_interests, default=["Nature"] if idx == 0 else ["Beach"], key=f"sq_int_{idx}")
            m_avoid = st.multiselect(f"Avoid", available_interests, key=f"sq_avoid_{idx}")
            
            squad_profiles.append({
                "name": m_name,
                "budget": m_bud,
                "interests": m_int,
                "avoid_interests": m_avoid
            })

    if st.button("Run Squad Sync", type="primary"):
        with st.spinner("Calculating consensus across member profiles..."):
            squad_res = squad_recommend(
                members_profiles=squad_profiles,
                origin_lat=DEFAULT_LAT,
                origin_lon=DEFAULT_LON,
                days=sq_days,
                fairness_weight=sq_fairness,
                mode=sq_mode,
                top_n=5
            )

        if squad_res.empty:
            st.error("No consensus destination found for these combined squad preferences.")
        else:
            st.markdown("### 🏆 Top Squad Destinations")
            st.dataframe(
              squad_res[["destination", "squad_score"]],
              use_container_width=True,
              hide_index=True
            )
            # Show per member breakdowns
            for _, row in squad_res.iterrows():
                with st.expander(f"📌 Member Breakdown for {row['destination']} (Squad Score: {row['squad_score']})"):
                    per_member = row["per_member_squad_scores"]
                    pm_df = pd.DataFrame(list(per_member.items()), columns=["Member", "Squad Score (%)"])
                    st.table(pm_df)


# -----------------------------------------------------------------------------
# TAB 5: COMPARE DESTINATIONS (compare_destinations)
# -----------------------------------------------------------------------------
with tab5:
    st.subheader("⚔️ Side-by-Side Destination Comparison")
    
    all_dest_list = sorted(df["destination"].dropna().unique().tolist())
    
    c1, c2 = st.columns(2)
    with c1:
        d1_name = st.selectbox("Destination 1", all_dest_list, index=0)
    with c2:
        d2_name = st.selectbox("Destination 2", all_dest_list, index=min(1, len(all_dest_list)-1))

    if st.button("Compare Destinations", type="primary"):
        comp_df, verdict, trade_offs = compare_destinations(d1_name, d2_name)
        
        if comp_df is not None:
            st.table(comp_df)
            
            col_v, col_t = st.columns(2)
            with col_v:
                st.markdown("### 🏆 Verdict Highlights")
                for v in verdict:
                    st.write(f"- {v}")
                    
            with col_t:
                st.markdown("### ⚖️ Trade-Off Winners")
                t_df = pd.DataFrame(list(trade_offs.items()), columns=["Category", "Winner"])
                st.table(t_df)