import torch
import torch.nn as nn
import torch.optim as optim

from gradient_accumulation.data import load_data
from gradient_accumulation.model import MultiClassImageClassifier, load_model, save_model, LR, MOMENTUM

EPOCHS = 5
BATCH_SIZE = 8


def train_eval_C():
    model = load_model("init_model")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    X_train, X_test, y_train, y_test = load_data()
    first_32_train = None

    total = len(X_train)
    step_size = total // BATCH_SIZE
    step_count = 0
    bar_width = 50

    model.train()
    step_count = 0
    for epoch in range(EPOCHS):
        print(f"epoch: {epoch}")
        for start in range(0, len(X_train), BATCH_SIZE):
            end = start + BATCH_SIZE
            x_batch = X_train[start: start + BATCH_SIZE]
            y_batch = y_train[start: start + BATCH_SIZE]

            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss /= 32 // BATCH_SIZE
            loss.backward()
            
            
            if end % 32 == 0:
                optimizer.step()
                optimizer.zero_grad()
                step_count += 1
                
                filled = bar_width * end // total
                bar = "#" * filled + "-" * (bar_width - filled)
                print(f"\r[{bar}] {end:2d}/{total} loss={loss:.4f} step={step_count}", end="", flush=True)

            if epoch == 0 and end == 32:   # 첫 32장 학습 저장
                save_model("C_first_32_train", model)
        print()

    save_model("model_C", model)

    model.eval()
    with torch.no_grad():
        predict = model(X_test).argmax(dim=1)
        correct = int((predict == y_test).sum().item())
        total = len(y_test)

    return (step_count, correct, total, predict)


if __name__ == "__main__":
    step_count, correct, total, _ = train_eval_C()
    print("모델 A 학습 결과")
    W_A = load_model("A_first_32_train").conv1.weight.detach()
    W_C = load_model("C_first_32_train").conv1.weight.detach()
    diff_A_C = (W_A - W_C).abs().max()
    print("방법\t첫32장 A와의 차이\t총 갱신 횟수\t정답 수/512\t정확도")
    print(f"A\t{diff_A_C:.5e}\t\t\t{step_count}\t\t{correct}/{total}\t\t{correct/total*100:.2f}%")