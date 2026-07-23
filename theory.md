# Theoretical Analysis for Decoder-Only Transformer Q&A Model

## 1. Project Objective

In this project, we build a decoder-only Transformer language model from scratch and train it on a machine learning question-answering dataset. Each training example is formatted as a single sequence:

```text
Question: ...
Answer: ...
```

Instead of treating question answering as a separate input-output task, the model treats it as a language modeling task. The model learns to predict the next token based on all previous tokens.

For a token sequence:

```text
w_1, w_2, ..., w_N
```

the model learns the joint probability:

```text
p_theta(w_1:N) = product from t=1 to N of p_theta(w_t | w_<t)
```

This means the model generates a sequence one token at a time. At each step, it predicts the next token using only the previous tokens.

---

## 2. Autoregressive Language Modeling

A decoder-only Transformer is an autoregressive model. “Autoregressive” means that the model predicts the next token based on tokens that came before it.

For example, given the sequence:

```text
Question: What is logistic regression?
Answer:
```

the model predicts the first answer token. After generating that token, the generated token becomes part of the input, and the model predicts the next token.

So generation happens step by step:

```text
Question: What is logistic regression?
Answer: Logistic
```

then:

```text
Question: What is logistic regression?
Answer: Logistic regression
```

then:

```text
Question: What is logistic regression?
Answer: Logistic regression is
```

This process continues until the model generates an end-of-sequence token or reaches the maximum generation length.

---

## 3. Training Objective: Maximum Likelihood Estimation

The model is trained using Maximum Likelihood Estimation, usually abbreviated as MLE.

Given a dataset D containing many question-answer sequences, MLE tries to maximize the probability that the model assigns to the observed training data.

The likelihood is:

```text
L(theta) = product over all examples in D of p_theta(w_1:N)
```

Because multiplying many probabilities can become numerically unstable, we usually maximize the log-likelihood instead:

```text
log L(theta) = sum over all examples in D of log p_theta(w_1:N)
```

Using the autoregressive factorization:

```text
log p_theta(w_1:N) = sum from t=1 to N of log p_theta(w_t | w_<t)
```

Therefore, training the model means maximizing:

```text
sum from t=1 to N of log p_theta(w_t | w_<t)
```

Equivalently, we minimize the negative log-likelihood:

```text
NLL(theta) = - sum from t=1 to N of log p_theta(w_t | w_<t)
```

In implementation, this is done using cross-entropy loss.

---

## 4. Why MLE Minimizes KL Divergence

Let p_D be the empirical data distribution, and let p_theta be the model distribution.

The empirical data distribution p_D represents the real distribution defined by the training dataset. The model distribution p_theta is the distribution learned by the Transformer.

The KL divergence from p_D to p_theta is:

```text
KL(p_D || p_theta) = sum_x p_D(x) log [p_D(x) / p_theta(x)]
```

This can be expanded as:

```text
KL(p_D || p_theta)
= sum_x p_D(x) log p_D(x) - sum_x p_D(x) log p_theta(x)
```

The first term is:

```text
sum_x p_D(x) log p_D(x)
```

This term depends only on the dataset, not on the model parameters theta. Therefore, during training, this term is constant.

So minimizing KL divergence is equivalent to maximizing:

```text
sum_x p_D(x) log p_theta(x)
```

This is exactly the expected log-likelihood of the model under the empirical data distribution.

Therefore:

```text
Minimizing KL(p_D || p_theta)
is equivalent to
Maximizing the likelihood of the observed data.
```

This shows that MLE training minimizes the KL divergence between the empirical data distribution and the model distribution.

In simple terms, MLE trains the model to make the real training examples as likely as possible. By doing this, the model distribution becomes closer to the empirical data distribution.

---

## 5. Cross-Entropy Loss in This Project

In this project, the model outputs logits with shape:

```text
batch_size x context_length x vocabulary_size
```

At each token position, the model predicts a probability distribution over all possible vocabulary tokens.

The target is the next token. For example:

```text
Input tokens:  [Question, :, What, is]
Target tokens: [:, What, is, logistic]
```

The input and target sequences are shifted by one position. This is the standard next-token prediction setup.

The cross-entropy loss compares the predicted probability distribution with the correct next token. If the model assigns high probability to the correct next token, the loss is low. If the model assigns low probability to the correct token, the loss is high.

Thus, minimizing cross-entropy loss is equivalent to maximizing the log-likelihood of the correct next tokens.

---

## 6. Causal Mask and Prevention of Information Leakage

A decoder-only Transformer must not look at future tokens during training. If the model could see future answer tokens, it would cheat by using the correct answer before predicting it.

To prevent this, we use a causal mask.

The causal mask is a lower-triangular matrix:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

A value of 1 means the token is allowed to attend to that position. A value of 0 means the token is blocked from attending to that position.

Because of this mask, each token can only attend to itself and previous tokens. It cannot attend to future tokens.

This is important because language generation should follow the rule:

```text
Predict the next token using only previous tokens.
```

The causal mask ensures that the model follows this autoregressive setting.

---

## 7. Self-Attention Mechanism

Self-attention allows each token to decide which previous tokens are important.

Each token is projected into three vectors:

```text
Query
Key
Value
```

The Query vector represents what the current token is looking for.
The Key vector represents what information each token contains.
The Value vector contains the actual information to be combined.

The attention score is computed using the dot product between Query and Key:

```text
Attention score = QK^T / sqrt(d_k)
```

Then softmax converts the scores into attention weights:

```text
Attention weights = softmax(Attention scores)
```

Finally, the attention weights are used to combine the Value vectors:

```text
Attention output = Attention weights x V
```

This allows the model to dynamically focus on important previous tokens.

For example, when generating an answer to:

```text
Question: What is logistic regression?
Answer:
```

the model should pay attention to important question tokens such as “logistic” and “regression.”

---

## 8. Multi-Head Attention

The model uses multi-head attention. Instead of performing attention once, the model splits the hidden representation into several attention heads.

Each attention head can learn a different type of relationship.

For example:

```text
One head may focus on the question topic.
One head may focus on grammar.
One head may focus on repeated technical terms.
One head may focus on the answer structure.
```

In this project, the model uses 4 attention heads.

Multi-head attention allows the model to understand the sequence from multiple perspectives.

---

## 9. Attention Score Visualization

The project also visualizes attention scores for a sample sentence.

The attention map shows how strongly each token attends to other tokens. The y-axis represents the query tokens, and the x-axis represents the key tokens.

A bright cell means high attention weight. A dark cell means low attention weight.

Because the model uses a causal mask, the attention map should show a lower-triangular structure. This means tokens can attend to previous tokens but not future tokens.

This confirms that the model is following the autoregressive language modeling rule.

In our visualization, the attention map shows that tokens mostly attend to themselves and earlier tokens. This provides evidence that the causal mask is working correctly.

---

## 10. Experimental Observations

During training, the training loss decreased significantly. This shows that the model successfully learned patterns from the training set.

However, the test loss and perplexity remained relatively high. This suggests that the model may overfit the small training dataset.

This is expected because:

```text
The dataset is small.
The model is trained from scratch.
The tokenizer is simple.
The model size is limited.
```

Although the generated answers are not perfect, the project successfully demonstrates the full decoder-only Transformer pipeline:

```text
Dataset loading
Tokenization
Next-token prediction
Causal self-attention
Transformer training
Answer generation
Evaluation
Attention visualization
```

---

## 11. Conclusion

This project implements a decoder-only Transformer for machine learning question answering. The model is trained using next-token prediction on question-answer sequences.

The theoretical foundation is Maximum Likelihood Estimation. MLE maximizes the probability of the observed training data, which is equivalent to minimizing the KL divergence between the empirical data distribution and the model distribution.

The causal mask ensures that the model cannot look at future tokens, preserving the autoregressive generation process. Attention visualization further confirms that the model attends only to previous tokens and itself.

Overall, the project demonstrates the core principles of GPT-style language modeling in a small, interpretable implementation.
