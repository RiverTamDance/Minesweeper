#The environment, with reset(), step(), observation_space and action_space
import numpy as np
import numpy.typing as npt

class Environment:
    
    
    def __init__(self, x):
        self.x = x

    
    def reset(self) -> npt.NDArray[np.uint8]:
        

    
    def step(self, action):

        reward = ...
        terminated = ...
        truncated = ...

        return self.state, reward, terminated, truncated, {}

    @property
    def state(self):...


    @property 
    def action_mask(self): ...