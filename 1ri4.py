import numpy as np
GRID_SIZE = 5
DELIVERY_POINT = (4, 4)
NO_FLY_ZONES = [(1, 1), (2, 2), (3, 3)]
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
GAMMA = 0.9 
THRESHOLD = 1e-4
def get_next_state(s, a):
    r, c = s
    if a == 'UP': r = max(r - 1, 0)
    elif a == 'DOWN': r = min(r + 1, GRID_SIZE - 1)
    elif a == 'LEFT': c = max(c - 1, 0)
    elif a == 'RIGHT': c = min(c + 1, GRID_SIZE - 1)
    return (r, c)
def get_reward(s):
    if s == DELIVERY_POINT: return 10
    if s in NO_FLY_ZONES: return -10
    return -1  
def evaluate_policy(policy, V):
    while True:
        delta = 0
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                s = (r, c)
                if s == DELIVERY_POINT: continue
                old_v = V[r, c]
                action = policy[s]
                next_s = get_next_state(s, action)
                V[r, c] = get_reward(next_s) + GAMMA * V[next_s[0], next_s[1]]
                delta = max(delta, abs(old_v - V[r, c]))
        if delta < THRESHOLD: break
    return V
def improve_policy(policy, V):
    policy_stable = True
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = (r, c)
            if s == DELIVERY_POINT: continue
            old_action = policy[s]
            action_values = []
            for a in ACTIONS:
                next_s = get_next_state(s, a)
                val = get_reward(next_s) + GAMMA * V[next_s[0], next_s[1]]
                action_values.append(val)
            best_action = ACTIONS[np.argmax(action_values)]
            policy[s] = best_action
            if old_action != best_action:
                policy_stable = False
    return policy, policy_stable
V = np.zeros((GRID_SIZE, GRID_SIZE))
policy = { (r, c): np.random.choice(ACTIONS) for r in range(GRID_SIZE) for c in range(GRID_SIZE) }
stable = False
iterations = 0
while not stable:
    V = evaluate_policy(policy, V)
    policy, stable = improve_policy(policy, V)
    iterations += 1
print(f"Optimal Policy found in {iterations} iterations.")
# Simple visual map of the policy
symbols = {'UP': '↑', 'DOWN': '↓', 'LEFT': '←', 'RIGHT': '→'}
for r in range(GRID_SIZE):
    row = [symbols[policy[(r, c)]] if (r, c) != DELIVERY_POINT else '★' for c in range(GRID_SIZE)]
    print(" ".join(row))
