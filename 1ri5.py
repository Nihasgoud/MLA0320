import numpy as np
GRID_SIZE = 5
PICKUP_LOCATIONS = [(0, 4), (4, 0)]
TRAFFIC_JAMS = [(2, 2), (1, 2), (3, 2)]
GAMMA = 0.95
THRESHOLD = 1e-4
ACTIONS = {
    'N': (-1, 0),
    'S': (1, 0),
    'E': (0, 1),
    'W': (0, -1)
}
def get_reward(state):
    if state in PICKUP_LOCATIONS: return 10
    if state in TRAFFIC_JAMS: return -5
    return -1
def value_iteration():
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    while True:
        delta = 0
        new_V = np.copy(V)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if (r, c) in PICKUP_LOCATIONS:
                    continue
                action_values = []
                for action, (dr, dc) in ACTIONS.items():
                    next_r = max(0, min(GRID_SIZE - 1, r + dr))
                    next_c = max(0, min(GRID_SIZE - 1, c + dc))
                    reward = get_reward((next_r, next_c))
                    action_values.append(reward + GAMMA * V[next_r, next_c])
                best_value = max(action_values)
                delta = max(delta, abs(V[r, c] - best_value))
                new_V[r, c] = best_value
        V = new_V
        if delta < THRESHOLD:
            break
    policy = {}
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if (r, c) in PICKUP_LOCATIONS:
                policy[(r, c)] = '★'
                continue
            best_act = None
            best_val = -float('inf')
            for action, (dr, dc) in ACTIONS.items():
                nr, nc = max(0, min(GRID_SIZE - 1, r + dr)), max(0, min(GRID_SIZE - 1, c + dc))
                val = get_reward((nr, nc)) + GAMMA * V[nr, nc]
                if val > best_val:
                    best_val = val
                    best_act = action
            policy[(r, c)] = best_act
    return V, policy
values, opt_policy = value_iteration()
print("Optimal Dispatch Policy (N, S, E, W):")
for r in range(GRID_SIZE):
    row = [opt_policy[(r, c)] for c in range(GRID_SIZE)]
    print("  ".join(row))
