"""Offline motorsport analytics from published PlayerClone artifacts."""
import base64
from html import escape
import json
from pathlib import Path
import shlex

import altair as alt
import pandas as pd
import streamlit as st

from game.track import TRACKS
from ml.cloning.policy import ROOT
from ml.cloning.__main__ import CLUSTERS, FEATURES
from ml.tournament.__main__ import OUTPUT

BASE = Path(__file__).resolve().parent
EDA = Path("data/local/eda")
PAGES = ["Project Overview", "Dataset & Behaviour Analysis", "Driver Intelligence",
         "Model Performance", "Human vs AI", "Tournament Results", "System Architecture"]
RED = "#ff525c"
BEHAVIOUR = {"mean_abs_speed": "Mean absolute speed (px/s)", "acceleration_ratio": "Acceleration ratio",
             "steering_changes_per_s": "Steering changes per second", "collision_interval_ratio": "Collision interval ratio"}


def read(path):
    return json.loads(path.read_text())


def plot_image(path):
    if path.is_file():
        st.image(str(path))
    else:
        st.info(f"Plot unavailable: {path.name}. Regenerate it using the README instructions.")


def label(key):
    return key.replace("synthetic_driver_", "Driver ").replace("_", " ").title().replace("Rf", "RF").replace("Mlp", "MLP")


@st.cache_data
def stylesheet():
    font = base64.b64encode((BASE/"game/fonts/Play-Bold.ttf").read_bytes()).decode()
    return ("@font-face{font-family:PlayLocal;src:url(data:font/ttf;base64," + font + ") format('truetype');font-weight:700;}" +
            (BASE/"dashboard_assets/site.css").read_text())


@st.cache_data
def circuit_art():
    # Project the game's centerline into a layered isometric circuit illustration.
    points = " ".join(f"{(x*.53+y*.14):.1f},{(y*.31-x*.045+34):.1f}" for x,y in TRACKS[0].centerline)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 565 292">
    <defs><pattern id="grid" width="26" height="22" patternUnits="userSpaceOnUse" patternTransform="skewX(-24)">
    <path d="M26 0H0V22" fill="none" stroke="#71535b" stroke-width=".65"/></pattern></defs>
    <rect x="22" y="26" width="530" height="235" fill="url(#grid)" opacity=".58"/>
    <g fill="none" stroke-linejoin="round"><polygon points="{points}" transform="translate(0 13)" stroke="#100f13" stroke-width="20"/>
    <polygon points="{points}" transform="translate(0 7)" stroke="#7d3944" stroke-width="19"/>
    <polygon points="{points}" stroke="#e5b9bb" stroke-width="19"/>
    <polygon points="{points}" stroke="#f44250" stroke-width="19" stroke-dasharray="11 13"/>
    <polygon points="{points}" stroke="#313139" stroke-width="13"/>
    <polygon points="{points}" stroke="#d78d92" stroke-width="1.2" stroke-dasharray="4 5"/></g></svg>"""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def cards(items):
    blocks = []
    for name, value, detail in items:
        blocks.append(f'<div class="pc-card"><small>{escape(name)}</small><strong>{escape(str(value))}</strong>'
                      f'<p>{escape(detail)}</p></div>')
    html('<div class="pc-grid">' + ''.join(blocks) + '</div>')


def header(page, description):
    html(f'<header class="pc-title"><small>PlayerClone / {PAGES.index(page)+1:02d}</small>'
         f'<h1>{escape(page)}</h1><p>{escape(description)}</p></header>')


def overview():
    html(f'<section class="pc-hero"><article><small class="pc-kicker">Behavioural cloning / synthetic telemetry</small>'
         '<h1>PlayerClone <span>AI</span></h1><p>Learn steering and throttle from scripted drivers, then put each policy '
         'back on the circuit to measure how it races.</p></article>'
         f'<img alt="Isometric racing line of Sandy Serpentine" src="{circuit_art()}">'
         '<figcaption>KART_01 &nbsp; / &nbsp; SANDY SERPENTINE</figcaption></section>')
    data = read(EDA/"eda_summary.json")["overview"]
    models = read(ROOT/"metrics.json")
    winner = models["winner"]
    cards([("Observations", f"{data['quality']['rows']:,}", "Pre-action telemetry"),
           ("Sessions", data["sessions"], f"{data['players']} simulated drivers"),
           ("Frozen policies", len(models["validation"]), "General and personalized"),
           ("Test joint accuracy", f"{models['test'][winner]['joint']:.1%}", label(winner) + " · validation selection")])
    st.subheader("From recorded commands to racing laps")
    left, right = st.columns(2)
    with left:
        st.write("Offline prediction compares a policy’s commands with recorded actions on unseen sessions.")
        st.dataframe(pd.DataFrame(data["splits"]), hide_index=True)
    with right:
        st.write("Closed-loop evaluation measures completion, time and collisions when a policy drives its own trajectory.")
        board = pd.read_csv(OUTPUT/"leaderboard.csv")
        cards([("Tournament completions", f"{board.completed.sum()} / {len(board)}", f"{board.track.nunique()} circuits")])
    st.caption("The experiment uses synthetic drivers. Human imitation has not been validated.")


def dataset():
    header(PAGES[1], "Compare training-session behaviour and inspect coverage across all splits.")
    frame = pd.read_csv(FEATURES/"behaviour_features.csv")
    sessions = pd.read_csv(EDA/"session_statistics.csv")
    a,b = st.columns(2)
    player = a.selectbox("Driver", ["All", *sorted(frame.player_id.unique())], format_func=label)
    track = b.selectbox("Circuit", ["All", *sorted(frame.track_id.unique())])
    if player != "All":
        frame = frame[frame.player_id.eq(player)]
    if track != "All":
        frame = frame[frame.track_id.eq(track)]
    coverage = sessions[sessions.session_id.isin(frame.session_id)].groupby("split").agg(
        Sessions=("session_id","nunique"), Observations=("observations","sum")).reindex(["train","validation","test"]).fillna(0)
    st.subheader("Session split")
    st.dataframe(coverage)
    field = st.selectbox("Behaviour measure", list(BEHAVIOUR), format_func=BEHAVIOUR.get)
    train = frame[frame.split.eq("train")].copy()
    if not train.empty:
        train["Driver"] = train.player_id.map(label)
        chart = alt.Chart(train).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Driver:N",axis=alt.Axis(labelAngle=0)), y=alt.Y(f"mean({field}):Q",title=BEHAVIOUR[field]),
            xOffset="track_id:N", color=alt.Color("track_id:N",title="Circuit",scale=alt.Scale(range=[RED,"#9aa5b5"])),
            tooltip=["Driver","track_id",alt.Tooltip(f"mean({field}):Q",format=".3f")])
        st.altair_chart(chart.properties(height=265),width="stretch")
    with st.expander("Original EDA · all training drivers"):
        plot_image(EDA/"07_player_speed.png")
        st.dataframe(pd.read_csv(EDA/"player_statistics.csv"),hide_index=True)


def intelligence():
    header(PAGES[2], "Compare the training profiles that personalize each driver’s policy.")
    profiles = read(CLUSTERS/"profiles.json")
    frame = pd.DataFrame.from_dict(profiles["players"],orient="index",columns=profiles["fields"])
    cards([(label(p), f"{row.mean_abs_speed:.1f} px/s",
            f"{row.steering_changes_per_s:.2f} steering changes/s · {profiles['training_sessions'][p]} training runs")
           for p,row in frame.iterrows()])
    a,b = st.columns(2)
    drivers = a.multiselect("Compare drivers",list(frame.index),default=list(frame.index)[:2], format_func=label)
    field = b.selectbox("Profile feature",list(frame),format_func=label)
    if drivers:
        st.bar_chart(frame.loc[drivers,[field]].rename(index=label,columns={field:label(field)}),color=RED,height=215)
        with st.expander("Full feature profiles"):
            st.dataframe(frame.loc[drivers].rename(index=label).T)
    else:
        st.info("Choose at least one driver for comparison.")
    m = read(CLUSTERS/"metrics.json")
    st.subheader("Cluster structure")
    cards([("K-Means", m["selected_k"], "Validation-selected clusters"),
           ("Gaussian mixture",m["selected_components"],"Diagonal covariance components"),
           ("PCA projection",f"{sum(m['explained_variance_ratio']):.1%}","Training variance explained"),
           ("Test agreement",f"{m['ari_by_split']['test']:.3f}","Adjusted Rand index")])
    plot_image(CLUSTERS/"pca.png")
    st.caption("Each point is a session. Track geometry and the small number of training runs limit interpretation.")


def performance():
    header(PAGES[3], "Compare frozen predictions with recorded test actions. Joint accuracy requires both commands to match.")
    metrics = read(ROOT/"metrics.json")
    latency = read(ROOT.with_suffix(".latency.json"))
    winner = metrics["winner"]
    cards([("Validation selection",label(winner), "Highest validation joint accuracy"),
           ("Validation joint",f"{metrics['validation'][winner]['selected']:.2%}","Whole-session holdout"),
           ("Test joint",f"{metrics['test'][winner]['joint']:.2%}","Frozen model"),
           ("Inference",f"{latency[winner]:.2f} ms","Median single-row pipeline latency")])
    st.caption(metrics["selection"])
    rows = []
    for key,v in metrics["test"].items():
        rows.append({"Policy":label(key),"Joint":v["joint"],"Steering accuracy":v["steering"]["accuracy"],
                     "Throttle accuracy":v["throttle"]["accuracy"],"Steering macro F1":v["steering"]["macro_f1"],
                     "Throttle macro F1":v["throttle"]["macro_f1"],"Action similarity":v["action_distribution_similarity"],
                     "Latency (ms)":latency.get(key)})
    comparison = pd.DataFrame(rows).sort_values("Joint",ascending=False)
    st.subheader("Test results · policies and baselines")
    st.dataframe(comparison,hide_index=True,column_config={"Joint":st.column_config.ProgressColumn(format="%.3f",min_value=0,max_value=1)})
    a,b = st.columns(2)
    model = a.selectbox("Inspect predictions",list(metrics["test"]),index=list(metrics["test"]).index(winner),format_func=label)
    groups = metrics["test"][model]["per_player"]
    player = b.selectbox("Test driver",["All",*groups],format_func=label)
    stats = metrics["test"][model] if player=="All" else groups[player]
    st.subheader(f"Confusion matrices · {stats['joint']:.1%} joint accuracy")
    for col,target in zip(st.columns(2),("steering","throttle")):
        col.write(f"**{target.title()}**")
        matrix = pd.DataFrame(stats[target]["confusion"],index=["−1","0","+1"],columns=["−1","0","+1"])
        # Use a light-on-dark palette and print each count for accessible reading.
        col.dataframe(matrix.style.format("{:d}").map(lambda v:"background-color:#682c34;color:white" if v else "color:#aaa"))
    st.caption("Rows are actual commands. Columns are predicted commands. Accuracy and F1 use a 0–1 scale.")


def duels():
    header(PAGES[4], "Configure a desktop ghost race and review completed duels.")
    html('<div class="pc-grid"><div class="pc-card pc-blue"><small>HUMAN LANE</small><strong>Keyboard driver</strong>'
         '<p>Arrow keys steer, accelerate and brake.</p></div><div class="pc-card pc-red"><small>AI LANE</small>'
         '<strong>Cloned policy</strong><p>Runs independently on the same circuit.</p></div></div>')
    metrics = read(ROOT/"metrics.json")
    names = list(metrics["validation"])
    a,b,c = st.columns(3)
    model = a.selectbox("AI opponent",names,index=names.index(metrics["winner"]),format_func=label)
    profile_option = ""
    if model.startswith("personalized_"):
        profile = b.selectbox("Opponent profile",sorted(read(CLUSTERS/"profiles.json")["players"]),format_func=label)
        profile_option = " --profile " + shlex.quote(profile)
    else:
        b.caption("General policies use game state alone.")
    track = c.selectbox("Duel circuit",[t.track_id for t in TRACKS])
    st.subheader("Launch on desktop")
    st.code(f".venv/bin/python -m game.duel --model {shlex.quote(model)}{profile_option} --track {shlex.quote(track)}",language="bash")
    st.caption("Run from the repository root. Finish one lap or reach 30 simulated seconds. Escape exits without saving.")
    st.subheader("Recorded duels")
    records = sorted(Path("data/local/duels").glob("*.json"),reverse=True)
    if records:
        race = read(st.selectbox("Saved race",records,format_func=lambda p:p.stem))
        st.write(f"{label(race['model'])} · {race['ai']['track']}")
        if race["model"].startswith("personalized_"):
            st.caption(f"Opponent profile · {label(race['profile'])}")
        st.dataframe(pd.DataFrame([dict(Lane="Human", **race["human"]), dict(Lane="AI", **race["ai"])]), hide_index=True)
    else:
        st.info("No saved duel yet. Finish a desktop race to see its timing, speed and collision data here.")


def tournament():
    header(PAGES[5], "One-lap ghost runs ranked by finish time, then unfinished runs by progress.")
    board = pd.read_csv(OUTPUT/"leaderboard.csv")
    track = st.selectbox("Leaderboard circuit",sorted(board.track.unique()))
    entries = board[board.track.eq(track)].reset_index(drop=True)
    finishers = entries[entries.completed]
    cards([("Circuit",track,f"{len(entries)} entries"),
           ("Finished",f"{len(finishers)} / {len(entries)}","One-lap runs"),
           ("Fastest lap",f"{finishers.seconds.min():.2f} s" if len(finishers) else "—",
            label(finishers.model.iloc[0]) if len(finishers) else "No finisher")])
    ranking = entries.assign(Rank=range(1,len(entries)+1),Policy=entries.model.map(label),
                             Profile=entries.profile.map(label),Status=entries.completed.map({True:"Finished",False:"Timed out"}),
                             **{"Lap (s)":entries.seconds.where(entries.completed)})
    st.dataframe(ranking[["Rank","Policy","Profile","Status","Lap (s)","seconds","laps","collisions","progress","mean_speed"]]
                 .rename(columns={"seconds":"Elapsed (s)","mean_speed":"Mean speed (px/s)"}),hide_index=True)


def architecture():
    header(PAGES[6], "Follow one recorded decision from the game to a frozen policy and back onto the track.")
    stages = [
        ("Collection","RaceSession captures sensor state before applying each steering and throttle command."),
        ("Preprocessing","Validate telemetry and episode boundaries. Allocate whole sessions to train, validation or test."),
        ("Feature engineering","Produce causal inputs per decision and retrospective behaviour summaries per session."),
        ("Clustering","Fit training-only scaling and PCA. Compare K-Means and diagonal GMM assignments."),
        ("Player profiles","Aggregate each driver’s training behaviour. Exclude the current session when constructing its training profile."),
        ("Supervised learning","Train general and personalized RF and MLP classifiers. Select command history on validation."),
        ("Offline evaluation","Freeze policies and score test decisions against recorded commands and baselines."),
        ("Runtime inference","Apply the shared causal extractor and predict the next command at 20 Hz."),
        ("Closed-loop evaluation","Feed commands into 60 Hz physics. Measure laps, elapsed time, speed and collisions.")]
    sections = [("Telemetry → session tables",stages[:3]),("Session tables → frozen policies",stages[3:6]),
                ("Frozen policies → evaluation",stages[6:])]
    for title,group in sections:
        st.subheader(title)
        html('<div class="pc-flow">' + ''.join(
            f'<div class="pc-card"><h3>{name}</h3><p>{desc}</p></div>' for name,desc in group) + '</div>')


def show():
    st.set_page_config(page_title="PlayerClone AI · Racing analytics",layout="wide")
    html("<style>"+stylesheet()+"</style>")
    with st.sidebar:
        html('<div class="pc-brand"><i class="pc-mark"></i><span>PlayerClone <b>AI</b></span></div>')
        page = st.radio("Race analytics",PAGES,format_func=lambda p:f"{PAGES.index(p)+1:02d} · {p}")
        st.divider()
        st.caption("Synthetic driving study · local artifacts")
    handlers = [overview,dataset,intelligence,performance,duels,tournament,architecture]
    try:
        handlers[PAGES.index(page)]()
    except FileNotFoundError as error:
        st.warning(f"Missing local artifact: {error.filename}. Follow the matching reproduction step in README.md.")
    except (json.JSONDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        st.warning(f"This saved artifact could not be read. Check the pipeline output. {error}")


show()
