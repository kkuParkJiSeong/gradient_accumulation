import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42

def load_data():
    digits = load_digits()
    X = (digits.images / 16.0).reshape(-1, 64)
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=1280, stratify=y, random_state=SEED, shuffle=True
    )

    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(y_test, dtype=torch.long),
    )
