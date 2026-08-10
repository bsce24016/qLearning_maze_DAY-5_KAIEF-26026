# 🧠 Q-Learning Maze Agent

A Reinforcement Learning project that teaches an agent to navigate a maze using the **Q-Learning algorithm**.

The project implements Q-Learning from scratch using Python and NumPy and provides an interactive **Streamlit dashboard** for training, visualization, and analysis.

---

## 🚀 Features

- Q-Learning implemented from scratch
- Custom maze environment
- Epsilon-greedy action selection
- Q-table based learning
- Configurable learning rate
- Configurable discount factor
- Configurable epsilon decay
- Training over multiple episodes
- Reward tracking
- Training success-rate calculation
- Learned path visualization
- Q-table visualization
- Interactive Streamlit dashboard

---

## 🧠 What is Q-Learning?

Q-Learning is a model-free Reinforcement Learning algorithm.

An agent interacts with an environment by:

```text
State
  ↓
Choose Action
  ↓
Environment
  ↓
Reward + New State
  ↓
Update Q-Value
  ↓
Repeat

The goal is to learn which action is best for every state.

📐 Q-Learning Formula

The Q-value is updated using the Bellman equation:

Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]

Where:

Q(s,a) = Current Q-value

α = Learning Rate

r = Reward

γ = Discount Factor

s = Current State

a = Current Action

s' = Next State

a' = Next Action
🗺️ Maze Environment

The project uses a custom 5 × 5 maze.

S  .  .  .  .
.  #  #  .  .
.  .  .  #  .
.  #  .  .  .
.  .  .  .  G

Where:

S = Starting position
G = Goal
# = Wall
. = Free cell

The agent starts at:

(0, 0)

and must reach:

(4, 4)
🎁 Reward System

The environment provides rewards based on the agent's actions.

Reach Goal       → +100
Normal Movement  → -1
Hit Wall         → -10
Hit Boundary     → -10

The negative movement reward encourages the agent to find shorter paths.

🎯 Available Actions

The agent has four possible actions:

0 → Up
1 → Down
2 → Left
3 → Right
🔎 Epsilon-Greedy Strategy

The agent uses an epsilon-greedy strategy to balance:

Exploration

Trying new actions.

Exploitation

Choosing the action with the highest learned Q-value.

Initially:

epsilon = 1.0

The agent mostly explores.

During training, epsilon decreases until it reaches the minimum value.

This allows the agent to gradually transition from exploration to exploitation.

📊 Q-Table

The maze contains:

5 × 5 = 25 states

Each state has four possible actions.

Therefore, the Q-table has:

25 × 4

values.

Conceptually:

             Up    Down    Left    Right

State 0      Q     Q       Q       Q
State 1      Q     Q       Q       Q
State 2      Q     Q       Q       Q
...
State 24     Q     Q       Q       Q

As training progresses, these values are updated based on rewards received from the environment.

📁 Project Structure
day5-qlearning-maze/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── environment/
│   ├── __init__.py
│   └── maze.py
│
├── agent/
│   ├── __init__.py
│   ├── q_learning.py
│   └── trainer.py
│
└── utils/
    ├── __init__.py
    └── visualization.py
🧩 Project Components
environment/maze.py

Contains the custom maze environment.

Responsibilities:

Maze creation
State management
Environment reset
Action execution
Reward calculation
Goal detection
agent/q_learning.py

Contains the Q-Learning implementation.

Responsibilities:

Q-table creation
State conversion
Epsilon-greedy action selection
Q-value updates
Epsilon decay
agent/trainer.py

Controls the training process.

Responsibilities:

Running training episodes
Interacting with the environment
Updating the Q-table
Tracking rewards
Tracking successful episodes
Extracting the learned path
utils/visualization.py

Contains visualization functions.

Responsibilities:

Drawing the maze
Displaying the learned path
Plotting training rewards
app.py

Contains the Streamlit interface.

The dashboard allows users to:

Configure training parameters
Train the agent
View training statistics
View reward progression
Visualize the learned path
Inspect the Q-table
⚙️ Installation
1. Clone the repository
git clone https://github.com/YOUR_USERNAME/day5-qlearning-maze.git
2. Enter the project
cd day5-qlearning-maze
3. Create a virtual environment
python -m venv venv
4. Activate the environment

Windows:

venv\Scripts\activate
5. Install dependencies
pip install -r requirements.txt
📦 Dependencies

The project uses:

numpy
pandas
streamlit
matplotlib

Install them using:

pip install -r requirements.txt
▶️ Run the Application

Start Streamlit:

streamlit run app.py

The application provides controls for:

Training Episodes
Maximum Steps per Episode
Learning Rate
Discount Factor
Epsilon Decay

Then click:

🚀 Train Q-Learning Agent
📈 Training Statistics

After training, the dashboard displays:

Number of episodes
Successful episodes
Success rate
Final epsilon
Training reward graph

The reward graph helps visualize how the agent's performance changes during training.

🗺️ Learned Path

After training, the agent uses the learned Q-table to select the best actions.

The application displays the resulting path from:

Start
  ↓
Learned Actions
  ↓
Goal

This allows the user to visually inspect the learned policy.

🎛️ Hyperparameters
Learning Rate

Controls how quickly new information changes existing Q-values.

α = 0.1
Discount Factor

Controls how much the agent values future rewards.

γ = 0.95
Epsilon

Controls exploration.

Initial epsilon = 1.0
Epsilon Decay

Controls how quickly exploration decreases.

epsilon_decay = 0.995
🎯 Learning Objectives

This project demonstrates practical understanding of:

Reinforcement Learning
Q-Learning
Markov Decision Processes
States
Actions
Rewards
Policies
Exploration vs Exploitation
Epsilon-Greedy Strategy
Bellman Equation
Q-Tables
Reinforcement Learning Training
Python
NumPy
Streamlit
Data Visualization
🔮 Future Improvements

Possible improvements include:

Larger and randomly generated mazes
Animated agent movement
Multiple maze environments
Deep Q-Network (DQN)
Episode replay
Policy visualization
State-value visualization
Adjustable reward functions
Model saving and loading
Training speed optimization
Streamlit Cloud deployment
👨‍💻 Author

Hamza Khan

Machine Learning / AI Projects

📄 License

This project is created for educational and portfolio purposes.


Save it as:

```text
README.md