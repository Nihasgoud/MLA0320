import numpy as np
import math
import random
import matplotlib.pyplot as plt
PRICES = [10, 20, 30, 40, 50]
TRUE_CONVERSION_RATES = [0.8, 0.5, 0.3, 0.15, 0.05]
TRUE_REVENUES = [p * r for p, r in zip(PRICES, TRUE_CONVERSION_RATES)]
OPTIMAL_PRICE_IDX = np.argmax(TRUE_REVENUES)
NUM_TRIALS = 10000
def simulate_customer(price_idx):
    if random.random() < TRUE_CONVERSION_RATES[price_idx]:
        return PRICES[price_idx]
    return 0
def epsilon_greedy(epsilon=0.1):
    counts = np.zeros(len(PRICES))
    values = np.zeros(len(PRICES))
    total_revenue = 0
    history = []
    for t in range(1, NUM_TRIALS + 1):
        if random.random() < epsilon:
            idx = random.randint(0, len(PRICES) - 1)
        else:
            idx = np.argmax(values)
        reward = simulate_customer(idx)
        counts[idx] += 1
        values[idx] += (reward - values[idx]) / counts[idx]
        total_revenue += reward
        history.append(total_revenue)
    return history
def ucb():
    counts = np.zeros(len(PRICES))
    values = np.zeros(len(PRICES))
    total_revenue = 0
    history = []
    for idx in range(len(PRICES)):
        reward = simulate_customer(idx)
        counts[idx] += 1
        values[idx] = reward
        total_revenue += reward
        history.append(total_revenue)
    for t in range(len(PRICES) + 1, NUM_TRIALS + 1):
        bonuses = [values[i] + 50 * math.sqrt(2 * math.log(t) / counts[i]) for i in range(len(PRICES))]
        idx = np.argmax(bonuses)
        reward = simulate_customer(idx)
        counts[idx] += 1
        values[idx] += (reward - values[idx]) / counts[idx]
        total_revenue += reward
        history.append(total_revenue)
    return history
def thompson_sampling():
    alpha = np.ones(len(PRICES)) 
    beta = np.ones(len(PRICES))
    total_revenue = 0
    history = []
    for t in range(NUM_TRIALS):
        samples = [np.random.beta(alpha[i], beta[i]) * PRICES[i] for i in range(len(PRICES))]
        idx = np.argmax(samples)
        reward = simulate_customer(idx)
        total_revenue += reward
        if reward > 0:
            alpha[idx] += 1
        else:
            beta[idx] += 1
        history.append(total_revenue)
    return history
eg_res = epsilon_greedy()
ucb_res = ucb()
ts_res = thompson_sampling()
print(f"Final Revenue - E-Greedy: ${eg_res[-1]}")
print(f"Final Revenue - UCB:      ${ucb_res[-1]}")
print(f"Final Revenue - Thompson: ${ts_res[-1]}")
