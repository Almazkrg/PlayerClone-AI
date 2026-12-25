"""Local analytics from the PlayerClone pipeline's published artifacts."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ml.cloning.policy import ROOT
from ml.cloning.__main__ import CLUSTERS
from ml.tournament.__main__ import OUTPUT


def read(path):
    return json.loads(path.read_text())


def show():
    st.set_page_config(page_title="PlayerClone AI", layout="wide")
    pages = ["Project Overview", "Dataset & Behaviour Analysis", "Clustering & Player Profiles",
             "Model Performance", "Human vs AI", "Tournament Results"]
    st.sidebar.title("PlayerClone AI")
    page = st.sidebar.radio("Race analytics", pages, format_func=lambda p:f"{pages.index(p)+1:02d}. {p}")
    st.title(page)
    eda = Path("data/local/eda")
    if page == pages[0]:
        overview = read(eda/"eda_summary.json")["overview"]
        for col, (name, value) in zip(st.columns(3), [("Synthetic sessions", overview["sessions"]),
                                     ("Observations", overview["quality"]["rows"]), ("Tracks", overview["tracks"])]):
            col.metric(name,value)
        st.write(f"{overview['players']} scripted drivers supplied pre-action telemetry at {overview['actual_hz']:.1f} Hz.")
        st.dataframe(pd.DataFrame(overview["splits"]), hide_index=True)
        st.caption("Human imitation has not been validated.")
    elif page == pages[1]:
        st.image(str(eda/"07_player_speed.png"))
        st.dataframe(pd.read_csv(eda/"player_statistics.csv"),hide_index=True)
    elif page == pages[2]:
        st.image(str(CLUSTERS/"pca.png"))
        prof = read(CLUSTERS/"profiles.json")
        player = st.selectbox("Training profile", sorted(prof["players"]))
        st.dataframe(pd.DataFrame({"Feature":prof["fields"],"Mean":prof["players"][player]}),hide_index=True)
        counts = prof["training_sessions"]
        st.caption(f"{sum(counts.values())} training sessions support these clusters. This profile averages {counts[player]} runs. Track geometry affects similarity.")
    elif page == pages[3]:
        m = read(ROOT/"metrics.json")
        latency = read(ROOT.with_suffix(".latency.json"))
        st.write(f"Validation selection · {m['winner']}")
        st.caption(m["selection"])
        st.dataframe(pd.DataFrame([dict(model=k,joint=v["joint"],steering_accuracy=v["steering"]["accuracy"],
                      throttle_accuracy=v["throttle"]["accuracy"],steering_F1=v["steering"]["macro_f1"],
                      throttle_F1=v["throttle"]["macro_f1"],action_similarity=v["action_distribution_similarity"],
                      median_ms=latency.get(k)) for k,v in m["test"].items()]),hide_index=True)
        model = st.selectbox("Test predictions", list(m["test"]))
        groups = m["test"][model]["per_player"]
        player = st.selectbox("Player", ["All", *groups])
        stats = m["test"][model] if player == "All" else groups[player]
        st.metric("Joint accuracy", f"{stats['joint']:.1%}")
        for col,target in zip(st.columns(2),("steering","throttle")):
            col.subheader(target.capitalize())
            col.caption("Actual rows · predicted columns")
            col.dataframe(pd.DataFrame(stats[target]["confusion"],index=["−1","0","+1"],columns=["−1","0","+1"]))
    elif page == pages[4]:
        st.code(".venv/bin/python -m game.duel", language="bash")
        st.write("Use arrow keys to race the orange AI ghost. One lap or 30 seconds ends each lane.")
        records = sorted(Path("data/local/duels").glob("*.json"),reverse=True)
        if records:
            race = read(st.selectbox("Recorded duel",records,format_func=lambda p:p.stem))
            st.write(race["model"],race["profile"])
            st.dataframe(pd.DataFrame({k:race[k] for k in ("human","ai")}).T)
        else:
            st.info("Complete a desktop duel to see its race analytics here.")
    else:
        board = pd.read_csv(OUTPUT/"leaderboard.csv")
        st.caption("Independent ghost lanes · one lap · 30-second default deadline. Finishers rank by time, other lanes by progress.")
        track = st.selectbox("Track",board.track.unique())
        st.dataframe(board[board.track.eq(track)],hide_index=True)


try:
    show()
except FileNotFoundError as error:
    st.warning(f"Missing artifact: {error.filename}. Run the matching pipeline step in README.md.")
