import numpy as np
class MarketEnv:
    def __init__(self, periods=50):
        self.periods = periods
        self.current_step = 0
        self.returns = np.random.normal(0.001, 0.02, periods)
    def step(self, action):
        market_return = self.returns[self.current_step]
        reward = market_return if action == 1 else 0
        self.current_step += 1
        done = self.current_step >= self.periods
        return reward, done
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def train_policy_gradient(epochs=1000, learning_rate=0.01):
    theta = np.random.randn()
    print("Training started...")
    for epoch in range(epochs):
        env = MarketEnv()
        actions = []
        rewards = []
        probs = []
        done = False
        while not done:
            prob_invest = sigmoid(theta)
            action = 1 if np.random.random() < prob_invest else 0
            reward, done = env.step(action)
            actions.append(action)
            probs.append(prob_invest)
            rewards.append(reward)
        total_return = sum(rewards)
        for i in range(len(actions)):
            action = actions[i]
            prob = probs[i]
            grad_log_pi = (1 - prob) if action == 1 else -prob
            theta += learning_rate * grad_log_pi * total_return
        if (epoch + 1) % 200 == 0:
            print(f"Epoch {epoch+1}: Current Investment Prob: {sigmoid(theta):.2%}")
    return theta
if __name__ == "__main__":
    final_theta = train_policy_gradient()
    final_prob = sigmoid(final_theta)
    print("-" * 30)
    print(f"Final Optimal Policy:")
    print(f"Probability of being in the market: {final_prob:.2%}")
    print(f"Probability of staying in cash: {1 - final_prob:.2%}")
