import streamlit as st

from agent.trainer import QLearningTrainer
from utils.visualization import (
    draw_maze,
    draw_training_rewards
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Q-Learning Maze Agent",
    page_icon="🧠",
    layout="wide"
)


# ==========================================================
# TITLE
# ==========================================================

st.title(
    "🧠 Q-Learning Maze Agent"
)

st.write(
    """
    Train a reinforcement learning agent to navigate
    a maze using **Q-Learning**.
    """
)


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header(
    "⚙️ Training Settings"
)

episodes = st.sidebar.slider(
    "Training Episodes",
    min_value=1000,
    max_value=20000,
    value=10000,
    step=1000
)

max_steps = st.sidebar.slider(
    "Maximum Steps per Episode",
    min_value=20,
    max_value=200,
    value=100,
    step=10
)


learning_rate = st.sidebar.slider(
    "Learning Rate (α)",
    min_value=0.01,
    max_value=1.0,
    value=0.1,
    step=0.01
)

discount_factor = st.sidebar.slider(
    "Discount Factor (γ)",
    min_value=0.1,
    max_value=1.0,
    value=0.95,
    step=0.05
)

epsilon_decay = st.sidebar.slider(
    "Epsilon Decay",
    min_value=0.90,
    max_value=0.999,
    value=0.995,
    step=0.001
)


# ==========================================================
# SESSION STATE
# ==========================================================

if "trainer" not in st.session_state:

    st.session_state.trainer = None


# ==========================================================
# TRAIN BUTTON
# ==========================================================

st.header(
    "1️⃣ Train the Agent"
)

if st.button(
    "🚀 Train Q-Learning Agent",
    type="primary"
):

    with st.spinner(
        "Training the reinforcement learning agent..."
    ):

        trainer = QLearningTrainer(
            episodes=episodes,
            max_steps=max_steps
        )

        # Apply selected hyperparameters
        trainer.agent.learning_rate = (
            learning_rate
        )

        trainer.agent.discount_factor = (
            discount_factor
        )

        trainer.agent.epsilon_decay = (
            epsilon_decay
        )

        trainer.train()

        st.session_state.trainer = trainer

    st.success(
        "Training completed successfully!"
    )


# ==========================================================
# TRAINED AGENT
# ==========================================================

if st.session_state.trainer is not None:

    trainer = st.session_state.trainer

    environment = trainer.environment

    # ------------------------------------------------------
    # Statistics
    # ------------------------------------------------------

    st.header(
        "2️⃣ Training Statistics"
    )

    statistics = trainer.get_statistics()

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Episodes",
            statistics["episodes"]
        )

    with col2:

        st.metric(
            "Successful Episodes",
            statistics["successes"]
        )

    with col3:

        st.metric(
            "Success Rate",
            f"{statistics['success_rate'] * 100:.2f}%"
        )

    with col4:

        st.metric(
            "Final Epsilon",
            f"{statistics['final_epsilon']:.4f}"
        )

    # ------------------------------------------------------
    # Reward chart
    # ------------------------------------------------------

    st.subheader(
        "📈 Training Progress"
    )

    reward_chart = draw_training_rewards(
        trainer.rewards
    )

    st.pyplot(
        reward_chart
    )

    # ------------------------------------------------------
    # Learned path
    # ------------------------------------------------------

    st.header(
        "3️⃣ Learned Maze Path"
    )

    path = trainer.get_optimal_path()

    col1, col2 = st.columns(2)

    with col1:

        maze_figure = draw_maze(
            environment,
            path
        )

        st.pyplot(
            maze_figure
        )

    with col2:

        st.subheader(
            "Agent Path"
        )

        if path:

            for index, state in enumerate(path):

                if index == 0:

                    st.write(
                        f"🏁 Start: `{state}`"
                    )

                elif state == environment.goal:

                    st.write(
                        f"🎯 Goal: `{state}`"
                    )

                else:

                    st.write(
                        f"➡️ Step {index}: `{state}`"
                    )

        else:

            st.warning(
                "The agent could not find a path."
            )

    # ------------------------------------------------------
    # Q-table
    # ------------------------------------------------------

    st.header(
        "4️⃣ Learned Q-Table"
    )

    st.write(
        """
        Each row represents a maze state and each column
        represents an action.
        """
    )

    st.dataframe(
        trainer.agent.q_table,
        use_container_width=True
    )

    # ------------------------------------------------------
    # Action mapping
    # ------------------------------------------------------

    st.info(
        """
        **Actions**

        `0` → Up

        `1` → Down

        `2` → Left

        `3` → Right
        """
    )