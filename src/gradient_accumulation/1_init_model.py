import torch

from gradient_accumulation import model, data

torch.manual_seed(data.SEED)   # 42
init_model = model.MultiClassImageClassifier()
model.save_model("init_model", init_model)