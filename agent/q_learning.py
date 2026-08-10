import random
import numpy as np


class QLearningAgent:

    def __init__(
        self,
        rows=5,
        cols=5,
        action_size=4,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    ):

       
        self.rows = rows
        self.cols = cols
        self.state_size = rows * cols
        self.action_size = action_size

        

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        # Exploration parameters
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

       

        self.q_table = np.zeros(
            (
                self.state_size,
                self.action_size
            )
        )

    # ======================================================
    # Convert (row, col) state into Q-table index
    # ======================================================

    def state_to_index(self, state):

        row, col = state

        return row * self.cols + col

    # ======================================================
    # Epsilon-Greedy Action Selection
    # ======================================================

    def choose_action(
        self,
        state,
        valid_actions=None
    ):

        state_index = self.state_to_index(
            state
        )

        # --------------------------------------------------
        # Exploration
        # --------------------------------------------------

        if random.random() < self.epsilon:

            if valid_actions:

                return random.choice(
                    valid_actions
                )

            return random.randint(
                0,
                self.action_size - 1
            )

        # --------------------------------------------------
        # Exploitation
        # --------------------------------------------------

        q_values = self.q_table[
            state_index
        ]

        # If valid actions are provided,
        # only consider those actions.
        if valid_actions:

            best_action = max(
                valid_actions,
                key=lambda action: q_values[action]
            )

            return best_action

        return int(
            np.argmax(q_values)
        )

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        valid_next_actions=None
    ):

        state_index = self.state_to_index(
            state
        )

        next_state_index = self.state_to_index(
            next_state
        )

        # Current Q-value
        current_q = self.q_table[
            state_index,
            action
        ]

        
        if done:

            target = reward

        

        else:

            if valid_next_actions:

                max_next_q = max(
                    self.q_table[
                        next_state_index,
                        valid_next_actions
                    ]
                )

            else:

                max_next_q = np.max(
                    self.q_table[
                        next_state_index
                    ]
                )

            target = (
                reward
                + self.discount_factor
                * max_next_q
            )

        
        new_q = (
            current_q
            + self.learning_rate
            * (target - current_q)
        )

        self.q_table[
            state_index,
            action
        ] = new_q


    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )