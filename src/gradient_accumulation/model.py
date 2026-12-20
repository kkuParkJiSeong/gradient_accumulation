import torch
import torch.nn as nn
from pathlib import Path

from gradient_accumulation.data import SEED

INIT_WEIGHTS_PATH = Path("models/")

EPOCHS = 5
LR = 0.1
MOMENTUM = 0.0

class MultiClassImageClassifier(nn.Module):
    def __init__(self, num_classes):
        super(MultiClassImageClassifier, self).__init__()

        self.conv1 = nn.Linear(64, 32)
        self.relu = nn.ReLU()
        self.conv2 = nn.Linear(32, 10)
        
    def forward(self, x):
        y = self.conv1(x)
        y = self.relu(y)
        y = self.conv2(y)


def save_model(model_name: str, model:MultiClassImageClassifier, path = INIT_WEIGHTS_PATH):
    save_path = path.joinpath(model_name)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)

def load_model(model_name: str, path = INIT_WEIGHTS_PATH):
    load_path = path.joinpath(model_name)
    load_path.parent.mkdir(parents=True, exist_ok=True)
    model = MultiClassImageClassifier()
    model.load_state_dict(torch.load(load_path))
    return model