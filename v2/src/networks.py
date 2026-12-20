# This script defines the network used in the project
import torch.nn as nn
import torch

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers == nn.Sequential(
            nn.Linear(9,9)
        )
    
    def forward(self, x):
        output = self.layers(x)
        return output

        