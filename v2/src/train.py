# This is the entry point for the project
# init
import agent
import env
import torch

def main(config):
    params = read(config)
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")
    #dtype = torch.float
    torch.set_default_device(device)
    torch.manual_seed(42)

    env = env.Environment()
    agent = agent.Agent()

    action = agent.act(obs)
    env.step(action)
    agent.learn()