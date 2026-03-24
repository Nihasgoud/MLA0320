import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
GRID_SIZE = 5
DELIVERY_POINTS = [(0, 4), (4, 4)]
GAMMA = 0.9
THRESHOLD = 1e-4
def get_next_state(s, a):
    r, c = s
    if a == 'N': r = max(r - 1, 0)
    elif a == 'S': r = min(r + 1, GRID_SIZE - 1)
    elif a == 'E': c = min(c + 1, GRID_SIZE - 1)
    elif a == 'W': c = max(c - 1, 0)
    return (r, c)
def compute_value_function(policy_type='random'):
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    actions = ['N', 'S', 'E', 'W']
    while True:
        delta = 0
        new_V = np.copy(V)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                s = (r, c)
                if s in DELIVERY_POINTS: continue
                v_sum = 0
                if policy_type == 'random':
                    for a in actions:
                        ns = get_next_state(s, a)
                        reward = 10 if ns in DELIVERY_POINTS else -1
                        v_sum += 0.25 * (reward + GAMMA * V[ns])
                else:
                    best_val = -float('inf')
                    for a in actions:
                        ns = get_next_state(s, a)
                        reward = 10 if ns in DELIVERY_POINTS else -1
                        best_val = max(best_val, reward + GAMMA * V[ns])
                    v_sum = best_val
                new_V[r, c] = v_sum
                delta = max(delta, abs(V[r, c] - new_V[r, c]))
        V = new_V
        if delta < THRESHOLD: break
    return V
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
v_random = compute_value_function('random')
v_optimal = compute_value_function('optimal')
sns.heatmap(v_random, annot=True, ax=ax[0], cmap="YlGnBu").set_title("Random Policy Value")
sns.heatmap(v_optimal, annot=True, ax=ax[1], cmap="YlGnBu").set_title("Optimal Policy Value")
plt.show()
