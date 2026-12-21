import torch
import torch.nn as nn
from pathlib import Path

from gradient_accumulation.data import SEED

INIT_WEIGHTS_PATH = Path("models/")

LR = 0.1
MOMENTUM = 0

class MultiClassImageClassifier(nn.Module):
    def __init__(self):
        super(MultiClassImageClassifier, self).__init__()

        self.conv1 = nn.Linear(64, 32)
        self.relu = nn.ReLU()
        self.conv2 = nn.Linear(32, 10)
        
    def forward(self, x):
        y = self.conv1(x)
        y = self.relu(y)
        y = self.conv2(y)
        return y

def save_model(model_name: str, model:MultiClassImageClassifier, path = INIT_WEIGHTS_PATH):
    if not model_name.endswith(".pt"):
        model_name = f"{model_name}.pt"

    save_path = path.joinpath(model_name)
    # 폴더가 없을 경우 생성
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)

def load_model(model_name: str, path = INIT_WEIGHTS_PATH):
    if not model_name.endswith(".pt"):
        model_name = f"{model_name}.pt"
        
    load_path = path.joinpath(model_name)
    # 모델이 존재하지 않을 경우 예외처리
    if not load_path.is_file():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {load_path} (1_init_model.py를 먼저 실행하세요)")

    model = MultiClassImageClassifier()
    model.load_state_dict(torch.load(load_path))
    return model
