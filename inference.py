from environment import EvacuationEnv
from baseline_agent import BaselineAgent

def run_inference():
    env = EvacuationEnv()
    agent = BaselineAgent()

    state = env.reset()
    total_reward = 0
    done = False

    while not done:
        action = agent.act(state)
        state, reward, done, _ = env.step(action)
        total_reward += reward

    return total_reward


if __name__ == "__main__":
    print("Final Reward:", run_inference())