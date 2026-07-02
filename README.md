# Linear and Logistic Regression from Scratch

This repo implements linear regression and logistic regression from scratch using NumPy.

The goal is to understand the core machine learning training loop:

data -> model -> prediction -> loss -> gradient -> update -> evaluation

This is a small Week 1 classical ML project before moving to MNIST, neural networks, transformers, and QML models.

## Files

- `linear_regression_numpy.py`
- `logistic_regression_numpy.py`
- `notes_mle_logreg.md`
- `README.md`

## Linear Regression

File: `linear_regression_numpy.py`

I implemented linear regression in two ways:

1. Closed-form solution using the normal equation
2. Gradient descent using manually derived gradients

Model:

y_hat = Xw + b

Loss:

MSE = mean((y_hat - y)^2)

The synthetic data was generated from the hidden rule:

true_w = [2.0, -3.0]
true_b = 1.5

### Linear Regression Results

theta_closed: [ 2.00661447 -2.99531641  1.49121103]

epoch 0, loss 7.564380
epoch 100, loss 0.009773
epoch 200, loss 0.009773
epoch 300, loss 0.009773
epoch 400, loss 0.009773
epoch 500, loss 0.009773
epoch 600, loss 0.009773
epoch 700, loss 0.009773
epoch 800, loss 0.009773
epoch 900, loss 0.009773

GD w: [ 2.00661447 -2.99531641]
GD b: 1.491211033651547

The closed-form solution and gradient descent solution match closely. Both recover parameters close to the true hidden rule.

## Logistic Regression

File: `logistic_regression_numpy.py`

I implemented binary logistic regression from scratch using:

- logits
- sigmoid
- binary cross-entropy loss
- gradient descent
- accuracy evaluation

The model first computes a logit:

z = Xw + b

Then sigmoid maps the logit to a probability:

p = sigmoid(z)

The hard label is produced by thresholding:

prediction = 1 if p >= 0.5 else 0

The loss is binary cross-entropy:

BCE = -mean(y log(p) + (1-y) log(1-p))

### Logistic Regression Results

epoch 0, loss 0.422024, acc 0.8700
epoch 100, loss 0.250481, acc 0.9700
epoch 200, loss 0.202248, acc 0.9933
epoch 300, loss 0.176283, acc 0.9933
epoch 400, loss 0.159254, acc 0.9933
epoch 500, loss 0.146916, acc 0.9933
epoch 600, loss 0.137413, acc 0.9967
epoch 700, loss 0.129783, acc 0.9967
epoch 800, loss 0.123469, acc 0.9967
epoch 900, loss 0.118123, acc 0.9967

final w: [ 4.73232803 -2.457356  ]
final b: 1.3705129730684593
final accuracy: 0.9966666666666667

The final logistic regression weights are not exactly equal to the original data-generating parameters because the probabilities were thresholded into hard 0/1 labels. What matters is that the learned decision boundary is similar and the accuracy is high.

## Key Concepts Learned

- Linear regression predicts continuous values.
- Logistic regression predicts a probability, then converts it to a hard label.
- Linear regression commonly uses MSE.
- Logistic regression commonly uses BCE / log loss.
- BCE is the negative log-likelihood of a Bernoulli/logistic model.
- Gradient descent updates parameters by moving opposite the gradient.
- Closed-form linear regression and gradient descent should agree on this simple least-squares problem.
- Loss decreasing means the optimization is working.
- Accuracy increasing means the classifier is making better hard-label predictions.

## How to Run

Run the linear regression script:

python linear_regression_numpy.py

Run the logistic regression script:

python logistic_regression_numpy.py

## Reflection

This project helped me understand the basic machine learning training loop:

prediction -> loss -> gradient -> update -> evaluation

This same structure will appear later in MNIST, MLPs, transformers, and QML models.

## MNIST MLP from Scratch

File: `mnist_mlp_numpy.py`

I implemented a one-hidden-layer MLP for MNIST using only NumPy.

Architecture:

- Input: 784 flattened pixels
- Hidden layer: 128 ReLU units
- Output layer: 10 logits for digits 0-9
- Softmax converts logits into class probabilities
- Cross-entropy is used as the loss

Training results:

epoch 1/5 train_loss 0.5539 train_acc 0.8558 test_loss 0.3119 test_acc 0.9118
epoch 2/5 train_loss 0.2905 train_acc 0.9168 test_loss 0.2481 test_acc 0.9311
epoch 3/5 train_loss 0.2367 train_acc 0.9325 test_loss 0.2109 test_acc 0.9407
epoch 4/5 train_loss 0.2002 train_acc 0.9432 test_loss 0.1868 test_acc 0.9479
epoch 5/5 train_loss 0.1736 train_acc 0.9503 test_loss 0.1660 test_acc 0.9517

Final test accuracy: 95.17%

Key takeaway:

This project showed how a neural network extends logistic regression by adding a nonlinear hidden layer and using backpropagation to train all parameters. 

Compared with logistic regression, the MLP adds one hidden layer and a ReLU nonlinearity. Logistic regression learns a direct linear mapping from input pixels to class logits, while the MLP first learns hidden features from the pixels and then classifies using those features. This makes the model more expressive and able to capture nonlinear digit patterns, but it also requires backpropagating through more parameters: W1, b1, W2, and b2.

## MNIST MLP with Validation and L2 Regularization

I extended the NumPy MNIST MLP by adding:

- a train/validation split
- L2 regularization
- train/validation history tracking
- loss and accuracy plots
- final test evaluation

Dataset split:

- train: 50,000 examples
- validation: 10,000 examples
- test: 10,000 examples

Hyperparameters:

- hidden_dim = 128
- batch_size = 128
- epochs = 5
- learning_rate = 0.1
- l2_lambda = 1e-4

Training history:

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---:|---:|---:|---:|---:|
| 1 | 0.6135 | 0.8461 | 0.3515 | 0.8984 |
| 2 | 0.3224 | 0.9125 | 0.2940 | 0.9146 |
| 3 | 0.2713 | 0.9270 | 0.2568 | 0.9258 |
| 4 | 0.2361 | 0.9379 | 0.2266 | 0.9364 |
| 5 | 0.2098 | 0.9452 | 0.1992 | 0.9429 |

Final held-out test result:

- test_loss = 0.1829
- test_acc = 0.9477

The train and validation curves both improved across epochs, suggesting the model was learning useful generalizable digit features rather than obviously overfitting.