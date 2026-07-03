import torch 
from torch.cpu import is_available
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")



batch_size = 128

transform = transforms.ToTensor()

train_full = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform,
)

test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

train_dataset, val_dataset = random_split(
    train_full,
    [50000, 10000],
    generator=torch.Generator().manual_seed(42),
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
)



class MLP(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 10),
        )

    def forward(self, x):
        return self.net(x)


model = MLP(hidden_dim=128).to(device)

print(model)

# X_batch = X_batch.to(device)
# logits = model(X_batch)

# print("logits shape:", logits.shape)

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-4)

# y_batch = y_batch.to(device)

# loss = criterion(logits, y_batch)

# print("initial loss:", loss.item())

# optimizer.zero_grad()
# loss.backward()
# optimizer.step()

# print("one optimizer step completed")

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size_actual = X_batch.size(0)
        total_loss += loss.item() * batch_size_actual

        preds = logits.argmax(dim=1)
        total_correct += (preds == y_batch).sum().item()
        total_examples += batch_size_actual

    avg_loss = total_loss / total_examples
    avg_acc = total_correct / total_examples

    return avg_loss, avg_acc

# train_loss, train_acc = train_one_epoch(
#     model,
#     train_loader,
#     criterion,
#     optimizer,
#     device,
# )

# print("one epoch train_loss:", train_loss)
# print("one epoch train_acc:", train_acc)

def evaluate(model, data_loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            batch_size_actual = X_batch.size(0)
            total_loss += loss.item() * batch_size_actual

            preds = logits.argmax(dim=1)
            total_correct += (preds == y_batch).sum().item()
            total_examples += batch_size_actual

    avg_loss = total_loss / total_examples
    avg_acc = total_correct / total_examples

    return avg_loss, avg_acc

# val_loss, val_acc = evaluate(model, val_loader, criterion, device)

# print("val_loss after one epoch:", val_loss)
# print("val_acc after one epoch:", val_acc)

epochs = 5

for epoch in range(1, epochs + 1):
    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device,
    )

    val_loss, val_acc = evaluate(
        model,
        val_loader,
        criterion,
        device,
    )

    print(
        f"epoch {epoch}/{epochs} "
        f"train_loss {train_loss:.4f} "
        f"train_acc {train_acc:.4f} "
        f"val_loss {val_loss:.4f} "
        f"val_acc {val_acc:.4f}"
    )

test_loss, test_acc = evaluate(
    model,
    test_loader,
    criterion,
    device,
)

print(f"final test_loss {test_loss:.4f} test_acc {test_acc:.4f}")