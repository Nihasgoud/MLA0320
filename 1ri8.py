import numpy as np
GRID_SIZE = 5
START = (0, 0)
GOAL = (4, 4)
TRAFFIC_LIGHT_POS = (2, 2)
class AutonomousCar:
    def __init__(self):
        self.pos = START
        self.light_green = True
        self.steps = 0
        self.total_reward = 0
    def move(self, action, policy_type):
        r, c = self.pos
        self.light_green = (self.steps // 3) % 2 == 0
        if policy_type == 'safe' and self.pos == TRAFFIC_LIGHT_POS and not self.light_green:
            action = 'WAIT'
        if action == 'WAIT':
            next_pos = (r, c)
        else:
            dr, dc = {'N': (-1,0), 'S': (1,0), 'E': (0,1), 'W': (0,-1)}[action]
            next_pos = (max(0, min(GRID_SIZE-1, r+dr)), max(0, min(GRID_SIZE-1, c+dc)))
        if self.pos == TRAFFIC_LIGHT_POS and not self.light_green and action != 'WAIT':
            self.total_reward -= 50
            print(f"Step {self.steps}: Traffic Violation! (Ran Red Light)")
        self.pos = next_pos
        self.steps += 1
        self.total_reward -= 1 
        if self.pos == GOAL:
            self.total_reward += 100
            return True
        return False
def evaluate(policy_name):
    car = AutonomousCar()
    actions = ['S', 'E'] 
    done = False
    while not done and car.steps < 20:
        act = np.random.choice(actions)
        done = car.move(act, policy_name)
    return car.total_reward, car.steps
safe_r, safe_s = evaluate('safe')
risky_r, risky_s = evaluate('random')
print(f"\nResults:")
print(f"Safe Policy  | Reward: {safe_r} | Steps: {safe_s}")
print(f"Risky Policy | Reward: {risky_r} | Steps: {risky_s}")
