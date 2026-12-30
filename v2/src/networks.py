# This script defines the network used in the project
import torch.nn as nn
import torch

class NeuralNetwork(nn.Module):
    def __init__(self, board_size):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(board_size, board_size)
        )
    
    def forward(self, x):
        output = self.layers(x)
        return output

        