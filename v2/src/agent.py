import random
from dataclasses import dataclass
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np


class Agent:
    def __init__(self, nn):
        self.nn = nn


    def act(self, obs, device, deterministic=False):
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

    def learn(self): ...

        train_state.Q_target.load_state_dict(train_state.Q_policy.state_dict())


    def on_episode_end(): ...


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