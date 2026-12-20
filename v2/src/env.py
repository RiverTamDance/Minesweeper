#The environment, with reset(), step(), observation_space and action_space

class Environment:
    
    
    def __init__(self, x):
        self.x = x

    
    def reset(self): ...

    
    def step(self, action): ...

    @property
    def observation_space(self):...


    @property 
    def action_space(self): ...