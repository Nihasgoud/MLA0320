import numpy as np
GRID_SIZE = 5
TERMINAL_STATE = (4, 4)  # Goal
ITEM_LOCATIONS = [(1, 2), (3, 1)]
OBSTACLES = [(2, 2), (4, 1)]
GAMMA = 0.9 
THRESHOLD = 1e-4 
V = np.zeros((GRID_SIZE, GRID_SIZE))
def get_reward(state):
    if state == TERMINAL_STATE: return 5
    if state in ITEM_LOCATIONS: return 2
    if state in OBSTACLES: return -2
    return -0.1
def get_next_state(state, action):
    r, c = state
    if action == 0: r = max(0, r - 1)
    if action == 1: r = min(GRID_SIZE - 1, r + 1)
    if action == 2: c = max(0, c - 1)
    if action == 3: c = min(GRID_SIZE - 1, c + 1)
    return (r, c)
while True:
    delta = 0
    new_V = np.copy(V)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if (r, c) == TERMINAL_STATE:
                continue
            v_temp = 0
            for action in range(4):
                next_s = get_next_state((r, c), action)
                reward = get_reward(next_s)
                v_temp += 0.25 * (reward + GAMMA * V[next_s])
            new_V[r, c] = v_temp
            delta = max(delta, abs(v_temp - V[r, c]))
    V = new_V
    if delta < THRESHOLD:
        break
print("Value Function (Heatmap of State Worth):")
print(np.round(V, 2))
