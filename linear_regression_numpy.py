import numpy as np

np.random.seed(42)

n = 200
d = 2

X = np.random.randn(n, d)

true_w = np.array([[2.0], [-3.0]])
true_b = 1.5

noise = 0.1 * np.random.randn(n, 1)
y = X @ true_w + true_b + noise

print("X shape: ", X.shape)
print("true_w shape: ", true_w.shape)
print("y shape: ", y.shape)

print("first 3 X rows: ")
print(X[:3])

print("first 3 y values: ")
print(y[:3])

#closed-form solution
X_aug = np.c_[X, np.ones((n, 1))]

theta_closed = np.linalg.inv(X_aug.T @ X_aug) @ X_aug.T @ y

print("X_aug shape:", X_aug.shape)
print("theta_closed shape:", theta_closed.shape)
print("theta_closed:", theta_closed.ravel())

#gradient descent
w = np.random.randn(d, 1)
b = 0.0

lr = 0.1
epochs = 1000

for epoch in range(epochs):
    y_hat = X @ w + b

    loss = np.mean((y_hat - y) ** 2)

    dw = (2 / n) * X.T @ (y_hat - y)
    db = (2 / n) * np.sum(y_hat -y)

    w -= lr * dw
    b -= lr * db

    if epoch % 100 == 0:
        print(f"epoch {epoch}, loss {loss:.6f}")

print("GD w: ", w.ravel())
print("GD b: ", b)

