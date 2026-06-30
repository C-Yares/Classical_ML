import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


np.random.seed(42)

n = 300
d = 2

X = np.random.randn(n, d)

true_w = np.array([[2.0], [-1.0]])
true_b = 0.5

logits = X @ true_w + true_b
probs = 1 / (1 + np.exp(-logits))

y = (probs > 0.5).astype(float)

print("X shape:", X.shape)
print("logits shape:", logits.shape)
print("probs shape:", probs.shape)
print("y shape:", y.shape)
print("first 10 logits:", logits[:10].ravel())
print("first 10 probs:", probs[:10].ravel())
print("first 10 labels:", y[:10].ravel())

w = np.random.randn(d, 1)
b = 0.0

lr = 0.1
epochs = 1000
eps = 1e-8

for epoch in range(epochs):
    z = X @ w + b
    p = sigmoid(z)

    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))

    dz = p - y
    dw = (1 / n) * X.T @ dz
    db = (1 / n) * np.sum(dz)

    w -= lr * dw
    b -= lr * db

    if epoch % 100 == 0:
        pred = (p >= 0.5).astype(float)
        acc = np.mean(pred == y)
        print(f"epoch {epoch}, loss {loss:.6f}, acc {acc:.4f}")

p = sigmoid(X @ w + b)
pred = (p >= 0.5).astype(float)
acc = np.mean(pred == y)

print("final w:", w.ravel())
print("final b:", b)
print("final accuracy:", acc)
