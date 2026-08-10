class MazeEnvironment:

    def __init__(self):

        self.grid = [
            [0, 0, 0, 0, 0],
            [0, -1, -1, 0, 0],
            [0, 0, 0, -1, 0],
            [0, -1, 0, 0, 0],
            [0, 0, 0, 0, "G"]
        ]

        self.rows = 5
        self.cols = 5

        # Starting position
        self.start = (0, 0)

        # Goal position
        self.goal = (4, 4)

        # Current agent position
        self.state = self.start

        # Actions
        self.actions = {
            0: "up",
            1: "down",
            2: "left",
            3: "right"
        }

    

    def reset(self):

        self.state = self.start

        return self.state

    
    def get_actions(self, state=None):

        if state is None:
            state = self.state

        return list(self.actions.keys())

   

    def step(self, action):

        row, col = self.state

        # Current position
        new_row = row
        new_col = col

        
        if action == 0:          # Up
            new_row -= 1

        elif action == 1:        # Down
            new_row += 1

        elif action == 2:        # Left
            new_col -= 1

        elif action == 3:        # Right
            new_col += 1

        else:
            raise ValueError(
                "Invalid action. Use 0, 1, 2, or 3."
            )

    
        if (
            new_row < 0
            or new_row >= self.rows
            or new_col < 0
            or new_col >= self.cols
        ):

            return self.state, -10, False

        
        if self.grid[new_row][new_col] == -1:

            return self.state, -10, False

    
        self.state = (
            new_row,
            new_col
        )

    
        if self.state == self.goal:

            return self.state, 100, True

        return self.state, -1, False