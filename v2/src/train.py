# This is the entry point for the project
from agent import Agent
from env import Environment
import torch
import buffer

def main(config):
    params = read(config)
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")
    #dtype = torch.float
    torch.set_default_device(device)
    torch.manual_seed(42)


    env = Environment()
    agent = Agent(...)
    #TODO: config episode count
    for episode in range(10_000):
        state = env.reset()
        done = False
        while not done:
            action = agent.select_action(state, env.action_mask)
            next_state, reward, terminated, truncated, info = env.step(action)
            agent.remember(SARS(state, action, reward, next_state))
            agent.learn()
            state = next_state
            done = terminated or truncated
