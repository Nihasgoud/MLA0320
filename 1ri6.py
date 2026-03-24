import numpy as np
import math
import random
AD_CTR = [0.02, 0.05, 0.12, 0.08, 0.04] 
NUM_ADS = len(AD_CTR)
TOTAL_IMPRESSIONS = 10000
def get_click(ad_index):
    """Simulates a user response: 1 for click, 0 for no click."""
    return 1 if random.random() < AD_CTR[ad_index] else 0
def run_epsilon_greedy(epsilon=0.1):
    count = np.zeros(NUM_ADS)
    sum_rewards = np.zeros(NUM_ADS)
    total_clicks = 0
    for i in range(TOTAL_IMPRESSIONS):
        if random.random() < epsilon:
            idx = random.randint(0, NUM_ADS - 1)
        else:
            idx = np.argmax(sum_rewards / (count + 1e-5))
        reward = get_click(idx)
        count[idx] += 1
        sum_rewards[idx] += reward
        total_clicks += reward
    return total_clicks
def run_ucb():
    count = np.zeros(NUM_ADS)
    sum_rewards = np.zeros(NUM_ADS)
    total_clicks = 0
    for i in range(TOTAL_IMPRESSIONS):
        idx = 0
        max_upper_bound = 0
        for k in range(NUM_ADS):
            if count[k] > 0:
                average_reward = sum_rewards[k] / count[k]
                delta_i = math.sqrt(2 * math.log(i + 1) / count[k])
                upper_bound = average_reward + delta_i
            else:
                upper_bound = 1e4 
            if upper_bound > max_upper_bound:
                max_upper_bound = upper_bound
                idx = k
        reward = get_click(idx)
        count[idx] += 1
        sum_rewards[idx] += reward
        total_clicks += reward
    return total_clicks
def run_thompson_sampling():
    alphas = np.ones(NUM_ADS)
    betas = np.ones(NUM_ADS)
    total_clicks = 0
    for i in range(TOTAL_IMPRESSIONS):
        samples = [np.random.beta(alphas[k], betas[k]) for k in range(NUM_ADS)]
        idx = np.argmax(samples)
        reward = get_click(idx)
        if reward == 1:
            alphas[idx] += 1
        else:
            betas[idx] += 1
        total_clicks += reward
    return total_clicks
eg_clicks = run_epsilon_greedy()
ucb_clicks = run_ucb()
ts_clicks = run_thompson_sampling()
print(f"Total Clicks (E-Greedy): {eg_clicks} (CTR: {eg_clicks/TOTAL_IMPRESSIONS:.2%})")
print(f"Total Clicks (UCB):      {ucb_clicks} (CTR: {ucb_clicks/TOTAL_IMPRESSIONS:.2%})")
print(f"Total Clicks (Thompson): {ts_clicks} (CTR: {ts_clicks/TOTAL_IMPRESSIONS:.2%})")
