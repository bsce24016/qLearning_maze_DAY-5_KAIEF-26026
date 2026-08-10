import matplotlib.pyplot as plt


def draw_maze(
    environment,
    path=None,
    figsize=(6, 6)
):
    """
    Draw the maze and optionally display
    the learned path.
    """

    fig, ax = plt.subplots(
        figsize=figsize
    )

    # --------------------------------------------------
    # Draw maze
    # --------------------------------------------------

    for row in range(environment.rows):

        for col in range(environment.cols):

            value = environment.grid[row][col]

            # Wall
            if value == -1:

                ax.add_patch(
                    plt.Rectangle(
                        (col, environment.rows - row - 1),
                        1,
                        1
                    )
                )

            # Goal
            elif (
                row,
                col
            ) == environment.goal:

                ax.add_patch(
                    plt.Rectangle(
                        (col, environment.rows - row - 1),
                        1,
                        1
                    )
                )

                ax.text(
                    col + 0.5,
                    environment.rows - row - 0.5,
                    "G",
                    ha="center",
                    va="center",
                    fontsize=20
                )

            # Start
            elif (
                row,
                col
            ) == environment.start:

                ax.add_patch(
                    plt.Rectangle(
                        (col, environment.rows - row - 1),
                        1,
                        1
                    )
                )

                ax.text(
                    col + 0.5,
                    environment.rows - row - 0.5,
                    "S",
                    ha="center",
                    va="center",
                    fontsize=20
                )

    # --------------------------------------------------
    # Draw grid
    # --------------------------------------------------

    ax.set_xlim(
        0,
        environment.cols
    )

    ax.set_ylim(
        0,
        environment.rows
    )

    ax.set_xticks(
        range(environment.cols + 1)
    )

    ax.set_yticks(
        range(environment.rows + 1)
    )

    ax.grid(True)

    ax.set_aspect("equal")

    # --------------------------------------------------
    # Draw learned path
    # --------------------------------------------------

    if path and len(path) > 1:

        x_values = []
        y_values = []

        for row, col in path:

            x_values.append(
                col + 0.5
            )

            y_values.append(
                environment.rows - row - 0.5
            )

        ax.plot(
            x_values,
            y_values,
            marker="o",
            linewidth=2
        )

    ax.set_title(
        "Q-Learning Maze"
    )

    return fig


def draw_training_rewards(
    rewards,
    window=100
):
    """
    Plot rewards obtained during training.
    """

    fig, ax = plt.subplots(
        figsize=(8, 4)
    )

    ax.plot(
        rewards,
        alpha=0.3
    )

    # Moving average
    if len(rewards) >= window:

        moving_average = []

        for i in range(
            window,
            len(rewards) + 1
        ):

            average = sum(
                rewards[
                    i - window:i
                ]
            ) / window

            moving_average.append(
                average
            )

        ax.plot(
            range(
                window - 1,
                len(rewards)
            ),
            moving_average,
            linewidth=2
        )

    ax.set_xlabel(
        "Episode"
    )

    ax.set_ylabel(
        "Total Reward"
    )

    ax.set_title(
        "Training Rewards"
    )

    ax.grid(True)

    return fig