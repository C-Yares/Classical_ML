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
    x_val,
    y_val,
    hidden_dim=128,
    batch_size=128,
    epochs=5,
    lr=0.1,
    l2_lambda=0.0,
    seed=42,
):
    W1, b1, W2, b2 = init_params(
        input_dim=784,
        hidden_dim=hidden_dim,
        output_dim=10,
        seed=seed,
    )
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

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
            data_loss = cross_entropy(probs, y_batch)
            reg_loss = l2_penalty(W1, W2, l2_lambda)
            loss = data_loss + reg_loss
            acc = accuracy(probs, y_batch)

            grads = backward(W2, cache, y_batch)
            grads["dW1"] += l2_lambda * W1
            grads["dW2"] += l2_lambda * W2
            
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

        val_loss, val_acc = evaluate(
            x_val,
            y_val,
            W1,
            b1,
            W2,
            b2,
            batch_size=512,
        )
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"epoch {epoch + 1}/{epochs} "
            f"train_loss {train_loss:.4f} "
            f"train_acc {train_acc:.4f} "
            f"val_loss {val_loss:.4f} "
            f"val_acc {val_acc:.4f}"
        )

    return W1, b1, W2, b2, history

def train_val_split(x_train, y_train, val_size=10000, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(x_train.shape[0])

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    x_val = x_train[val_idx]
    y_val = y_train[val_idx]

    x_train_small = x_train[train_idx]
    y_train_small = y_train[train_idx]

    return x_train_small, y_train_small, x_val, y_val

def l2_penalty(W1, W2, l2_lambda):
    return 0.5 * l2_lambda * (np.sum(W1 * W1) + np.sum(W2 * W2))


def plot_history(history, output_path="mnist_training_curves.png"):
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train loss")
    plt.plot(epochs, history["val_loss"], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MNIST MLP Loss")
    plt.legend()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    acc_path = output_path.replace(".png", "_accuracy.png")

    plt.figure()
    plt.plot(epochs, history["train_acc"], label="train acc")
    plt.plot(epochs, history["val_acc"], label="val acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("MNIST MLP Accuracy")
    plt.legend()
    plt.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path, acc_path


if __name__ == "__main__":
    x_train, y_train, x_test, y_test = load_mnist()

    # print("x_train shape:", x_train.shape)
    # print("y_train shape:", y_train.shape)
    # print("x_test shape:", x_test.shape)
    # print("y_test shape:", y_test.shape)

    # W1, b1, W2, b2 = train(
    #     x_train,
    #     y_train,
    #     x_test,
    #     y_test,
    #     hidden_dim=128,
    #     batch_size=128,
    #     epochs=5,
    #     lr=0.1,
    #     seed=42,
    # )

    x_train_small, y_train_small, x_val, y_val = train_val_split(
        x_train,
        y_train,
        val_size=10000,
        seed=42,
    )

    print("x_train_small shape:", x_train_small.shape)
    print("y_train_small shape:", y_train_small.shape)
    print("x_val shape:", x_val.shape)
    print("y_val shape:", y_val.shape)
    print("x_test shape:", x_test.shape)
    print("y_test shape:", y_test.shape)

    W1, b1, W2, b2 = init_params()

    penalty = l2_penalty(W1, W2, l2_lambda=1e-4)

    print("L2 penalty:", penalty)

    W1, b1, W2, b2, history = train(
        x_train_small,
        y_train_small,
        x_val,
        y_val,
        hidden_dim=128,
        batch_size=128,
        epochs=5,
        lr=0.1,
        l2_lambda=1e-4,
        seed=42,
    )

    readable_history = {
        key: [round(float(value), 4) for value in values]
        for key, values in history.items()
    }

    print("history:", readable_history)

    loss_path, acc_path = plot_history(history)

    print("saved loss curve:", loss_path)
    print("saved accuracy curve:", acc_path)

    test_loss, test_acc = evaluate(
        x_test,
        y_test,
        W1,
        b1,
        W2,
        b2,
        batch_size=512,
    )

    print(f"final test_loss {test_loss:.4f} test_acc {test_acc:.4f}")