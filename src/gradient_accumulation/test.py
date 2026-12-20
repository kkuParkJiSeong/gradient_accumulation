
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

