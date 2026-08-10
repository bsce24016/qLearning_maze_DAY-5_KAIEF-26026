from environment.maze import MazeEnvironment
from agent.q_learning import QLearningAgent


class QLearningTrainer:

    def __init__(
        self,
        episodes=10000,
        max_steps=100
    ):

        self.episodes = episodes
        self.max_steps = max_steps

        self.environment = MazeEnvironment()

        self.agent = QLearningAgent(
            rows=self.environment.rows,
            cols=self.environment.cols
        )

        self.rewards = []
        self.steps_per_episode = []
        self.successes = 0

    # ======================================================
    # Train Agent
    # ======================================================

    def train(self):

        self.rewards = []
        self.steps_per_episode = []
        self.successes = 0

        for episode in range(
            self.episodes
        ):

            state = self.environment.reset()

            total_reward = 0
            steps = 0

            for step in range(
                self.max_steps
            ):

                steps += 1

                valid_actions = (
                    self.get_valid_actions(
                        state
                    )
                )

                action = (
                    self.agent.choose_action(
                        state,
                        valid_actions
                    )
                )

                next_state, reward, done = (
                    self.environment.step(
                        action
                    )
                )

                valid_next_actions = (
                    self.get_valid_actions(
                        next_state
                    )
                )

                self.agent.update(
                    state,
                    action,
                    reward,
                    next_state,
                    done,
                    valid_next_actions
                )

                state = next_state

                total_reward += reward

                if done:

                    self.successes += 1

                    break

            # Decay exploration
            self.agent.decay_epsilon()

            self.rewards.append(
                total_reward
            )

            self.steps_per_episode.append(
                steps
            )

        return self.rewards

    # ======================================================
    # Find valid actions
    # ======================================================

    def get_valid_actions(
        self,
        state
    ):

        row, col = state

        valid_actions = []

        # Up
        if row > 0:
            if self.environment.grid[
                row - 1
            ][col] != -1:

                valid_actions.append(0)

        # Down
        if row < self.environment.rows - 1:
            if self.environment.grid[
                row + 1
            ][col] != -1:

                valid_actions.append(1)

        # Left
        if col > 0:
            if self.environment.grid[
                row
            ][col - 1] != -1:

                valid_actions.append(2)

        # Right
        if col < self.environment.cols - 1:
            if self.environment.grid[
                row
            ][col + 1] != -1:

                valid_actions.append(3)

        return valid_actions

    # ======================================================
    # Get learned path
    # ======================================================

    def get_optimal_path(self):

        state = self.environment.reset()

        path = [state]

        visited = set()

        for _ in range(
            self.max_steps
        ):

            # Goal reached
            if state == self.environment.goal:
                break

            # Avoid loops
            if state in visited:
                break

            visited.add(state)

            valid_actions = (
                self.get_valid_actions(
                    state
                )
            )

            if not valid_actions:
                break

            # Temporarily exploit learned policy
            old_epsilon = self.agent.epsilon

            self.agent.epsilon = 0

            action = (
                self.agent.choose_action(
                    state,
                    valid_actions
                )
            )

            self.agent.epsilon = old_epsilon

            next_state, _, done = (
                self.environment.step(
                    action
                )
            )

            path.append(
                next_state
            )

            state = next_state

            if done:
                break

        return path

    # ======================================================
    # Training statistics
    # ======================================================

    def get_statistics(self):

        return {
            "episodes": self.episodes,
            "successes": self.successes,
            "success_rate": (
                self.successes
                / self.episodes
            ),
            "final_epsilon": (
                self.agent.epsilon
            )
        }