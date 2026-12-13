import argparse
import gymnasium as gym
SEED = 42
N_EPISODES = 10
parser = argparse.ArgumentParser()
parser.add_argument("--render", action="store_true")
args = parser.parse_args()
env = gym.make("MountainCar-v0", render_mode="human" if args.render else None)
env.action_space.seed(SEED)
for episode in range(1, N_EPISODES + 1):
    if episode == 1:
        observation, info = env.reset(seed=SEED)
    else:
        observation, info = env.reset()
    start_pos = observation[0]
    total_reward = 0.0
    episode_over = False
    while not episode_over:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        episode_over = terminated or truncated
    print(f"Episode {episode}: start x = {start_pos:.4f}, total reward = {total_reward}")
env.close()
