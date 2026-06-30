# Logistic Regression and MLE

Logistic regression is used for binary classification, where each label is either 0 or 1.

The model first computes a logit:

z = Xw + b

The logit is a raw score. It can be any real number, so it is not yet a probability.

To convert the logit into a probability, logistic regression applies sigmoid:

p = sigmoid(z)

Now p represents the model's estimate of:

P(y = 1 | x)

## Bernoulli Assumption

For binary classification, we can model the label as a Bernoulli random variable.

That means:

y ~ Bernoulli(p)

For one training example, the Bernoulli likelihood is:

p^y (1 - p)^(1 - y)

If y = 1, this becomes:

p

If y = 0, this becomes:

1 - p

So the likelihood gives high value when the model assigns high probability to the observed label.

## Maximum Likelihood Estimation

Maximum likelihood estimation tries to choose parameters w and b that make the observed labels as probable as possible.

For the full dataset, the likelihood is the product of the probabilities for all examples.

Instead of maximizing likelihood directly, we usually maximize log-likelihood because sums are easier to work with than products.

The log-likelihood for one example is:

y log(p) + (1 - y) log(1 - p)

Machine learning training usually minimizes a loss, so we minimize the negative log-likelihood:

- [y log(p) + (1 - y) log(1 - p)]

This is binary cross-entropy.

## Main Takeaway

Binary cross-entropy is not an arbitrary loss function.

It is the negative log-likelihood of a Bernoulli model.

That is why BCE is the natural loss for binary logistic regression.