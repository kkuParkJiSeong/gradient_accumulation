## 실제 코드가 아닌 학습용

from sklearn.datasets import load_digits

# load data
print("Load Digits")

digits = load_digits()
print("digits image shape", digits.images.shape)

# label
X = digits.images / 16
X = X.reshape(-1, 64) # 개수, x좌표, y좌표 -> 개수, 1차원
y = digits.target

print("X shape:", X.shape)
print("y shape:", y.shape)


import torch
import gradient_accumulation.model as model
import gradient_accumulation.data as data

# 초기 모델 설정
torch.manual_seed(42)
X_train, X_test, y_train, y_test = data.load_data()
tmp_model = model.MultiClassImageClassifier()
model.save_model("tmp_model", tmp_model)

# 첫 32장 학습
print("첫 32장 학습 시작")
def train_32(model:model.MultiClassImageClassifier, batch_size:int, grad_acc:bool=False):
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    step_size = 32 // batch_size    # (int)(32 / batch_size)
    step_count = 0
    total = 32
    width = 20

    for start in range(0, 32, batch_size):
        end = start + batch_size
        x_batch = X_train[start: start + batch_size]
        y_batch = y_train[start: start + batch_size]

        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        if grad_acc:    # C만 적용
            loss = loss / step_size
        loss.backward()

        if not grad_acc:    # A, B 적용 (32장 / 8장 따로)
            optimizer.step()
            optimizer.zero_grad()
            step_count += 1
        filled = width * end // total
        bar = "#" * filled + "-" * (width - filled)
        print(f"\r[{bar}] {end:2d}/{total} loss={loss:.4f} step={step_count}", end="", flush=True)
    if grad_acc:    # C만 적용
        optimizer.step()
        optimizer.zero_grad()
        step_count += 1
    print()

    return model

model_A = model.load_model("tmp_model")
model_B = model.load_model("tmp_model")
model_C = model.load_model("tmp_model")

print("모델 A 학습"); model_A = train_32(model_A, 32)
print("모델 B 학습"); model_B = train_32(model_B, 8)
print("모델 C 학습"); model_C = train_32(model_C, 8, True)

# 첫 선형층의 가중치 비교
W_A = model_A.conv1.weight.detach()
W_B = model_B.conv1.weight.detach()
W_C = model_C.conv1.weight.detach()
diff_a_b = (W_A - W_B).abs().max()
diff_a_c = (W_A - W_C).abs().max()
print(f"A vs B: {diff_a_b:.5e}")
print(f"A vs C: {diff_a_c:.5e}")
# 비트로 찍기
print(f"bit A vs B: {diff_a_b.view(torch.int32):032b}")
print(f"bit A vs C: {diff_a_c.view(torch.int32):032b}")
# 가장 큰 가중치 차이의 실제 비트 값 찍기
print("실제 값 비교")
idx = (W_A - W_B).abs().argmax()
print(f"A[{idx}]: {W_A.view(torch.int32).flatten()[idx].item() & 0xFFFFFFFF:032b}")
print(f"B[{idx}]: {W_B.view(torch.int32).flatten()[idx].item() & 0xFFFFFFFF:032b}")
print(f"A XOR B[{idx}]: {W_A.view(torch.int32).flatten()[idx].item() ^ W_B.view(torch.int32).flatten()[idx].item():032b}")
idx = (W_A - W_C).abs().argmax()
print(f"A[{idx}]: {W_A.view(torch.int32).flatten()[idx].item() & 0xFFFFFFFF:032b}")
print(f"C[{idx}]: {W_C.view(torch.int32).flatten()[idx].item() & 0xFFFFFFFF:032b}")
print(f"A XOR C[{idx}]: {W_A.view(torch.int32).flatten()[idx].item() ^ W_C.view(torch.int32).flatten()[idx].item():032b}")


