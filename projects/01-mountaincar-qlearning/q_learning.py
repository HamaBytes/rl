import gymnasium as gym
import numpy as np

env = gym.make('MountainCar-v0')

N_BIN=(12,12)
position = np.array([-1.2, 0.6])
velocity = np.array([-0.07, 0.07])
low  = np.array([position[0], velocity[0]])
high = np.array([position[1], velocity[1]])
def discretize(state: np.ndarray) -> tuple[int, int]:
 pos, vel= state
 frac = (pos - low[0])/(high[0] - low[0])
 pos_idx = int(np.clip(np.floor(frac*N_BIN[0]), 0, N_BIN[0]-1))
 frac = (vel - low[1])/(high[1] - low[1])
 vel_idx = int(np.clip((np.floor(frac*N_BIN[1])), 0, N_BIN[0]-1))
 return  (pos_idx, vel_idx)

print(discretize(np.array([-0.5, 0.02])))