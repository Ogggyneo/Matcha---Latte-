# create the skeleton of a environment
import gymnasium as gym 
from gymnasium import spaces
#action
import numpy as np 
import mujoco
class MatchaEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(
            low = -1.0,
            high = 1.0,
            shape = (2,), #2 number of wheels
            dtype = np.float32
        )
        #observation 
        self.observation_space = spaces.Box(
            low = -np.inf,
            high = np.inf,
            shape = (4,), #x,y,theta,v
            dtype = np.float32
        ) 
        self.model = mujoco.MjModel.from_xml_path("matcha_latte.xml")
        self.data = mujoco.MjData(self.model)
        #testing purpose 
        print("Environment initialized")
        print(self.model.nq, self.model.nv)
        print("Action space:", self.action_space)
        print("Done")
        
        #reset physics
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[1] = np.random.uniform(-0.05, 0.05)  #small random y pos
            #return initial observation
        return self._get_obs(), {}
        
    def _get_obs(self):
        return np.array([
                self.data.qpos[0], 
                self.data.qvel[1],
                self.data.qvel[2],
                self.data.qvel[3],
        ], dtype=np.float32)
        #implementation step 
    def step(self, action):
            self.data.ctrl[:] = action * 2.0 
            mujoco.mj_step(self.model, self.data)
            obs = self._get_obs()
            reward = self.compute_reward()
            truncated = False
            
            return obs, reward, False, truncated, {}
            
    def compute_reward(self):
            angle = self.data.qpos[1]
            return 1.0 - angle * angle  #reward for staying upright
        
    def _is_fallen(self):
            return abs(self.data.qpos[1]) > 0.5
        



env = MatchaEnv()
obs, _ = env.reset()

for _ in range(100):
    action = env.action_space.sample()
    obs, reward, done, _, _ = env.step(action)
    if done:
        print("Robot fell")
        break

