import numpy as np
import random
NUM_AGENTS = 3
SHIFT_DURATION = 100
NUM_EPISODES = 1000
AVG_CALL_DURATION = 10
CALL_PROBABILITY = 0.3
def run_episode(policy_type='fcfs'):
    agent_busy_until = np.zeros(NUM_AGENTS)
    total_reward = 0
    for t in range(SHIFT_DURATION):
        agent_busy_until = np.maximum(0, agent_busy_until - 1)
        if random.random() < CALL_PROBABILITY:
            available_agents = np.where(agent_busy_until == 0)[0]
            if len(available_agents) > 0:
                if policy_type == 'fcfs':
                    chosen_agent = available_agents[0]
                duration = np.random.poisson(AVG_CALL_DURATION)
                agent_busy_until[chosen_agent] = duration
                total_reward += 10 
            else:
                total_reward -= 5
    return total_reward
episode_rewards = []
for _ in range(NUM_EPISODES):
    reward = run_episode('fcfs')
    episode_rewards.append(reward)
estimated_value = np.mean(episode_rewards)
print(f"Estimated Value (Average Shift Reward): {estimated_value:.2f}")
