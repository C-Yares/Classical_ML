from functools import cache
from re import T
from tkinter import W
import numpy as np

def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def softmax(z):
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def cross_entropy(probs, y):
    n = y.shape[0]
    eps = 1e-8
    correct_class_probs = probs[np.arange(n), y]
    return -np.mean(np.log(correct_class_probs + eps))

def accuracy(probs, y):
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y)

def load_mnist():
    try:
        from tensorflow.keras.datasets import mnist
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to load MNIST this way. "
            "Install it with: pip install tensorflow"
        ) from exc
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.reshape(x_train.shape[0], 28 * 28).astype(np.float32) / 255.0
    x_test = x_test.reshape(x_test.shape[0], 28 * 28).astype(np.float32) / 255.0

    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    return x_train, y_train, x_test, y_test

def init_params(input_dim=784, hidden_dim=128, output_dim=10, seed=42):
    rng = np.random.default_rng(seed)

    W1 = rng.normal(0, np.sqrt(2 / input_dim), size=(input_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim))

    W2 = rng.normal(0, np.sqrt(2 / input_dim), size=(hidden_dim, output_dim))
    b2 = np.zeros((1, output_dim))

    return W1, b1, W2, b2

def forward(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2 + b2
    probs = softmax(Z2)

    cache = {
        "X": X,
        "Z1": Z1,
        "A1": A1,
        "Z2": Z2,
        "probs": probs,
    }

    return probs, cache

def backward(W2, cache, y):
    X  = cache["X"]
    Z1 = cache["Z1"]
    A1 = cache["A1"]
    probs = cache["probs"]

    n = y.shape[0]

    dZ2 = probs.copy()
    dZ2[np.arange(n), y] -= 1
    dZ2 /= n
    
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * relu_grad(Z1)

    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    grads = {
        "dW1": dW1,
        "db1": db1,
        "dW2": dW2,
        "db2": db2,
    }

    return grads

def update_params(W1, b1, W2, b2, grads, lr):
    W1 -= lr * grads["dW1"]
    b1 -= lr * grads["db1"]
    W2 -= lr * grads["dW2"]
    b2 -= lr * grads["db2"]

    return W1, b1, W2, b2

def iterate_minibatches(X, y, batch_size, seed=None):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(X.shape[0])

    for start in range (0, X.shape[0], batch_size):
        batch_idx = indices[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]

def evaluate(X, y, W1, b1, W2, b2, batch_size=512):
    losses = []
    accs = []

    for X_batch, y_batch in iterate_minibatches(X, y, batch_size):
        probs, _ = forward(X_batch, W1, b1, W2, b2)
        losses.append(cross_entropy(probs, y_batch))
        accs.append(accuracy(probs, y_batch))

    return np.mean(losses), np.mean(accs)

def train(
    x_train,
    y_train,
    x_test,
    y_test,
    hidden_dim=128,
    batch_size=128,
    epochs=5,
    lr=0.1,
    seed=42,
):
    W1, b1, W2, b2 = init_params(
        input_dim=784,
        hidden_dim=hidden_dim,
        output_dim=10,
        seed=seed,
    )

    for epoch in range(epochs):
        batch_losses = []
        batch_accs = []

        for X_batch, y_batch in iterate_minibatches(
            x_train,
            y_train,
            batch_size=batch_size,
            seed=seed + epoch,
        ):
            probs, cache = forward(X_batch, W1, b1, W2, b2)
            loss = cross_entropy(probs, y_batch)
            acc = accuracy(probs, y_batch)

            grads = backward(W2, cache, y_batch)

            W1, b1, W2, b2 = update_params(
                W1,
                b1,
                W2,
                b2,
                grads,
                lr,
            )

            batch_losses.append(loss)
            batch_accs.append(acc)

        train_loss = np.mean(batch_losses)
        train_acc = np.mean(batch_accs)

        test_loss, test_acc = evaluate(
            x_test,
            y_test,
            W1,
            b1,
            W2,
            b2,
            batch_size=512,
        )

        print(
            f"epoch {epoch + 1}/{epochs} "
            f"train_loss {train_loss:.4f} "
            f"train_acc {train_acc:.4f} "
            f"test_loss {test_loss:.4f} "
            f"test_acc {test_acc:.4f}"
        )

    return W1, b1, W2, b2

if __name__ == "__main__":
    x_train, y_train, x_test, y_test = load_mnist()

    print("x_train shape:", x_train.shape)
    print("y_train shape:", y_train.shape)
    print("x_test shape:", x_test.shape)
    print("y_test shape:", y_test.shape)

    W1, b1, W2, b2 = train(
        x_train,
        y_train,
        x_test,
        y_test,
        hidden_dim=128,
        batch_size=128,
        epochs=5,
        lr=0.1,
        seed=42,
    )