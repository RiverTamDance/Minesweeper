from buffer import CircularBuffer
import random
from dataclasses import dataclass
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
from networks import NeuralNetwork
from collections import namedtuple

SARS = namedtuple("SARS", "state action reward next_state")

class Agent:
    # Sutton and Barto explicitly define the agent as both the learner and the decision maker.
    # The convention comes from how RL draws its boundary. 
    # The formalism has only two boxes, agent and environment, 
    # and the environment is whatever the agent can't arbitrarily change.
    def __init__(self, config):
        self.config = config
        board_size = self.config.row_count*self.config.column_count
        self.D = CircularBuffer(self.config.buffer_size)
        self.Q_policy = NeuralNetwork(board_size)
        self.Q_target = NeuralNetwork(board_size).load_state_dict(self.Q_policy.state_dict())

    def select_action(self, state, device, deterministic=False):
        #epsilon = max(get_epsilon(episode_count), EPSILON_MINIMUM)
        epsilon = 0.1

        if random.random() < epsilon:
            action = (random.randint(0,8), random.randint(0,8))
        else:
            tensor_state = torch.tensor(state, dtype=torch.float, device=device).unsqueeze(0)
            tensor_state = tensor_state.unsqueeze(0)
            action = int(torch.argmax(policy_network(tensor_state)).item())
            action = (a := action//9, action-a*9)
        return(action)

    def remember(self, transition):
        #store transition tuple (SARS)
        self.D.push(transition)

    def learn(self):
        transitions = self.D.sample(32)
        
        #this is my old training code
        batch = SARS(*zip(*transitions))
        states = torch.tensor(np.array(batch.state), dtype=torch.float, device=device).unsqueeze(1)
        actions = [x*9+y for x,y in batch.action]
        actions = torch.tensor(actions, device=device).unsqueeze(1)
        rewards = torch.tensor(batch.reward, device=device).unsqueeze(1)
        next_states = torch.tensor(np.array(batch.state),dtype=torch.float, device=device).unsqueeze(1)

        policy_values = train_state.Q_policy(states)
        policy_values = policy_values.gather(dim=1, index=actions)
        game_over = (next_states == 0).all()
        y = torch.where(game_over, rewards, rewards+train_state.gamma*torch.max(train_state.Q_target(next_states))) 


    def update_target_network(self):
        self.Q_target.load_state_dict(self.Q_policy.state_dict())

    def on_episode_end(): ...

    def decay_epsilon(): ...

    def save(): ...


    def load():
        Q_policy = NeuralNetwork().to(device)
        Q_policy.load_state_dict(torch.load(weights_path, weights_only=True))
        Q_target = NeuralNetwork().to(device)
        Q_target.load_state_dict(Q_policy.state_dict())
        optimizer = torch.optim.Adam(Q_policy.parameters(), lr=learning_rate)

        return TrainState(
            gamma = gamma,
            learning_rate = learning_rate,
            Q_policy = Q_policy,
            Q_target = Q_target,
            optimizer = optimizer
        )



@dataclass
class TrainState:
   gamma: float
   learning_rate: float
   Q_policy: nn.Module
   Q_target: nn.Module
   optimizer: torch.optim.Optimizer