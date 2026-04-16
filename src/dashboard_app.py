import os
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from env_usar import USARGridEnv
from models import Actor, CentralCritic
from explain_social_shapley import approximate_shapley
from explain_causal_features import causal_feature_attribution, FEATURE_NAMES

# ---------------- Dynamic Pathing ----------------
# This finds the exact folder where dashboard_app.py lives (.../src)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# This goes up one level to your main project folder (.../dual-xai-swarm-prototype-v2)
ROOT_DIR = os.path.dirname(SCRIPT_DIR)

# Construct absolute paths so Streamlit never gets confused
METRICS_PATH = os.path.join(ROOT_DIR, "runs", "logs", "metrics.csv")
CKPT_PATH = os.path.join(ROOT_DIR, "runs", "checkpoints", "final.pt")

# ---------------- UI Configuration ----------------
st.set_page_config(page_title="Rescue Drone Swarm AI", layout="wide", initial_sidebar_state="expanded")

st.title("🚁 Rescue Drone Swarm AI: Explanation Dashboard")
st.markdown("""
Welcome! This dashboard explains how a team of AI-powered drones works together to find survivors in a disaster zone. 
Navigate through the tabs below to understand **how well they learned**, **how they work as a team**, and **why they make specific decisions**.
""")


# ---------------- Helper Functions ----------------
@st.cache_resource
def load_models(path: str, obs_dim: int, act_dim: int, global_dim: int):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at: {path}")

    ckpt = torch.load(path, map_location="cpu")

    actor = Actor(obs_dim, act_dim)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    critic = CentralCritic(global_dim)
    try:
        critic.load_state_dict(ckpt["critic"])
    except RuntimeError:
        pass
    critic.eval()
    return actor, critic


def load_metrics_csv(path=METRICS_PATH):
    if not os.path.exists(path):
        st.error(f"🚨 Cannot find metrics file at: {path}")
        return None
    try:
        df = pd.read_csv(path)

        # --- AUTO-FILTER LATEST RUN ---
        # 1. Create a "run ID" that goes up every time the 'iter' number drops
        run_ids = (df['iter'] < df['iter'].shift(fill_value=0)).cumsum()
        # 2. Keep only the rows that match the very last run ID
        df = df[run_ids == run_ids.max()]
        # ------------------------------

        if len(df) == 0:
            st.warning(
                "⏳ File found, but it has 0 rows of data. Waiting for the AI to finish its first training iteration...")
            return None
        return df
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None


def policy_action(actor, obs):
    ot = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    logits = actor(ot)
    dist = torch.distributions.Categorical(logits=logits)
    return int(dist.sample().item())


def policy_fn(agent, obs):
    ot = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    logits = actor(ot)
    return int(torch.argmax(logits, dim=-1).item())


# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.header("⚙️ Simulation Settings")
    st.write("Adjust the disaster environment.")

    grid_size = st.slider("Grid size (Map size)", 8, 20, 12)
    n_agents = st.slider("Agents (Number of drones)", 2, 6, 3)
    n_survivors = st.slider("Survivors to find", 1, 8, 3)

    st.divider()
    st.header("🧠 AI Settings")
    k_steps = st.slider("Explain over K steps (Lookahead)", 10, 120, 30)

# Build env from current sliders
env = USARGridEnv(
    grid_size=grid_size,
    n_agents=n_agents,
    n_survivors=n_survivors,
    n_obstacles=max(6, int(grid_size * 1.2)),
    n_hazards=max(3, int(grid_size * 0.5)),
    max_steps=250,
    noise_std=0.03,
    scan_radius=1,
)

agents = env.agents
obs_dim = env.observation_spaces[agents[0]].shape[0]
act_dim = env.action_spaces[agents[0]].n
global_dim = obs_dim * len(agents)

# Load AI Models
try:
    actor, critic = load_models(CKPT_PATH, obs_dim, act_dim, global_dim)
except FileNotFoundError as e:
    st.error(f"⚠️ AI Models not found. Please run the training script (`mappo_train.py`) first to generate the models.")
    st.write(f"**Detailed Error:** {e}")
    st.stop()

# ---------------- Main Dashboard Layout (Tabs) ----------------
tab1, tab2, tab3 = st.tabs(["📊 1. Training Progress", "🗺️ 2. Live Map & Teamwork", "🧠 3. AI Decision Explainer"])

# ================= TAB 1: TRAINING METRICS =================
with tab1:
    st.header("Drone Team Training Progress")
    st.write("These charts show how the drones improved via trial-and-error.")

    m = load_metrics_csv()
    if m is None or len(m) == 0:
        st.info("No metrics loaded yet. Run the training script and refresh this page.")
    else:
        # Layout columns for charts
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Overall Team Score** (Mean Reward)")
            fig1 = plt.figure(figsize=(5, 3))
            plt.plot(m["iter"], m["reward_mean"], color="#1f77b4")
            st.pyplot(fig1)

        with c2:
            st.markdown("**Mission Success Rate** (% Survivors Found)")
            fig2 = plt.figure(figsize=(5, 3))
            plt.plot(m["iter"], m["success_rate"], color="#2ca02c")
            st.pyplot(fig2)

        with c3:
            st.markdown("**Map Coverage** (Exploration)")
            fig3 = plt.figure(figsize=(5, 3))
            plt.plot(m["iter"], m["coverage_mean"], color="#ff7f0e")
            st.pyplot(fig3)

        with st.expander("📂 View Raw Training Data"):
            st.dataframe(m.tail(10), use_container_width=True)

# ================= TAB 2: LIVE MAP & TEAMWORK =================
with tab2:
    col_map, col_team = st.columns([1, 1.2], gap="large")

    with col_map:
        st.header("Environment Snapshot")
        st.markdown("""
        **Map Legend:**
        * **0** = Empty Space
        * **1** = Obstacle (Wall)
        * **2** = Hazard (Danger)
        * **3** = Survivor
        * **7** = Drone
        """)

        grid = env.render()
        # Apply a subtle background gradient so it's easier to read visually
        styled_grid = pd.DataFrame(grid).style.background_gradient(cmap="Blues", low=0, high=1)
        st.dataframe(styled_grid, use_container_width=True)

    with col_team:
        st.header("Teamwork Contribution")
        st.info(
            "💡 **Who is the MVP?** We simulate the next few steps but artificially 'turn off' one drone at a time. A higher contribution score means the team suffered a lot without that drone.")

        with st.spinner("Calculating team contributions..."):
            shap = approximate_shapley(env, policy_fn, agents, k=k_steps)

        df = pd.DataFrame(
            [{"agent": a, "raw_contrib": shap["raw"][a], "norm_contrib": shap["norm"][a]} for a in agents]
        )

        total_effect = float(df["raw_contrib"].abs().sum())

        # UI Upgrade: Using st.metric for the big number
        st.metric(label="Overall Team Impact Score", value=f"{total_effect:.4f}")

        if total_effect < 1e-8:
            st.warning(
                "All contributions are close to 0 right now. This means no major team scoring events are expected in the next few steps. "
                "Try increasing 'Explain over K steps' in the sidebar."
            )
        else:
            st.bar_chart(df.set_index("agent")["raw_contrib"], color="#ff4b4b")

            with st.expander("View Contribution Data Table"):
                # UI Upgrade: Data bars inside the dataframe
                st.dataframe(
                    df.style.bar(subset=['raw_contrib', 'norm_contrib'], color='#ff4b4b'),
                    use_container_width=True
                )

# ================= TAB 3: AI DECISION EXPLAINER =================
with tab3:
    st.header("Inside the Drone's Mind")
    st.write("Select a specific drone to see exactly which pieces of sensor information it is relying on right now.")

    st.markdown("""
    **Action Legend:**
    `0`: Stay | `1`: Move Up | `2`: Move Down | `3`: Move Left | `4`: Move Right | `5`: Scan
    """)

    agent_pick = st.selectbox("🎯 Pick a Drone to inspect:", agents)
    obs = env.observe(agent_pick)

    with st.spinner("Analyzing AI decision process..."):
        res = causal_feature_attribution(actor, obs, device="cpu")

    df2 = pd.DataFrame(res["scores"], columns=["feature", "mean_delta", "std_delta"])

    # UI Upgrade: Clean metrics display
    met1, met2 = st.columns(2)
    met1.metric(label="Chosen Action", value=res['target_action'])
    met2.metric(label="AI Confidence Level", value=f"{(res['base_p'] * 100):.1f}%")

    st.divider()

    st.subheader("Sensor Importance")
    st.write(
        "The features with the highest `mean_delta` caused the biggest drop in confidence when scrambled, meaning they were the most important.")

    c_data, c_text = st.columns([1.5, 1])

    with c_data:
        # UI Upgrade: Data bars for quick visual scanning
        st.dataframe(
            df2.style.bar(subset=['mean_delta'], color='#00a4a6'),
            use_container_width=True
        )

    with c_text:
        top_feat = df2.iloc[0]["feature"]
        st.success(f"**Top Insight:** The AI is heavily relying on **`{top_feat}`** to make this decision.")

        try:
            feat_idx = FEATURE_NAMES.index(top_feat)
            obs2 = np.array(obs, dtype=np.float32).copy()
            obs2[feat_idx] = 0.0

            ot2 = torch.tensor(obs2, dtype=torch.float32).unsqueeze(0)
            logits2 = actor(ot2)
            dist2 = torch.distributions.Categorical(logits=logits2)
            p2 = float(dist2.probs.squeeze(0)[res["target_action"]].detach().cpu().numpy())

            st.warning(
                f"🚨 **Blindfold Test:**\n\n"
                f"If we erase the drone's ability to see **`{top_feat}`**, its confidence to take Action {res['target_action']} drops from **{(res['base_p'] * 100):.1f}%** down to **{(p2 * 100):.1f}%**."
            )
        except Exception:
            st.error("Feature deletion fidelity: (unable to compute for this run)")