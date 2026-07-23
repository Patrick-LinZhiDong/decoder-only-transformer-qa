# Decoder-Only Transformer for Machine Learning Q&A

This project implements a small GPT-style decoder-only Transformer from scratch in PyTorch for machine learning question answering. The goal is to understand the core components of autoregressive language modeling, including tokenization, token and position embeddings, causal multi-head self-attention, next-token prediction, cross-entropy loss, evaluation with perplexity, answer generation, and attention visualization.

The model is trained on the Hugging Face dataset `mjphayes/machine_learning_questions`. Each example is formatted as a single text sequence:

```text
Question: <question text>
Answer: <answer text>
```

The model learns to predict the next token at each position and can generate answers autoregressively from a question prompt.

## Project Structure

```text
.
├── config.py                         # Model and training hyperparameters
├── tokenizer.py                      # Simple word-level tokenizer
├── data.py                           # Dataset loading, Q&A formatting, and DataLoader
├── model.py                          # Decoder-only Transformer implementation
├── train.py                          # Training loop and checkpoint saving
├── evaluate.py                       # Test loss and perplexity evaluation
├── generate.py                       # Answer generation from question prompts
├── visualize_attention.py            # Attention score visualization
├── plot_training_loss.py             # Training loss curve plotting
├── plot_evaluation_comparison.py     # Test loss and perplexity comparison plots
├── theory.md                         # Theoretical explanation of MLE, KL, and causal masking
├── qa_transformer_best_checkpoint.pt
├── qa_transformer_final_checkpoint.pt
├── qa_transformer_checkpoint.pt
└── qa_transformer_dropout_checkpoint.pt
```

## Dataset

The project uses the Hugging Face dataset:

```text
mjphayes/machine_learning_questions
```

The dataset contains machine-learning-related question-answer pairs. In this implementation, the dataset is loaded with a train split and a test split. Each Q&A pair is converted into a single sequence using the format:

```text
Question: ...
Answer: ...
```

This allows the decoder-only Transformer to learn question answering as a causal language modeling task.

## Model Architecture

The model is a compact decoder-only Transformer with the following main settings:

```text
d_model = 128
n_heads = 4
n_layers = 4
context_length = 256
batch_size = 16
learning_rate = 3e-4
dropout = 0.1
max_iters = 1000
```

The architecture follows this pipeline:

```text
Q&A text
→ tokenizer
→ token IDs
→ token embeddings + position embeddings
→ 4 decoder Transformer blocks
→ final LayerNorm
→ LM head
→ next-token logits
```

Each Transformer block contains:

```text
LayerNorm → causal multi-head self-attention → residual connection
LayerNorm → feed-forward network → residual connection
```

A causal mask is used so that each token can only attend to itself and previous tokens. This prevents future-token leakage during next-token prediction.

## Training Objective

The model is trained using next-token prediction with cross-entropy loss.

At each token position, the model predicts a probability distribution over the vocabulary. The training target is the correct next token.

The basic loss idea is:

```text
loss = -log P(correct next token)
```

If the model assigns a high probability to the correct next token, the loss is low. If it assigns a low probability, the loss is high.

Theoretically, this training objective is related to maximum likelihood estimation. Maximizing the likelihood of the observed training data can be interpreted as minimizing KL divergence between the empirical data distribution and the model distribution.

## Installation

Create and activate a Python environment, then install the required packages:

```bash
pip install torch datasets matplotlib numpy
```

If using a CUDA-enabled GPU, install the CUDA version of PyTorch that matches your system.

## Training

To train the model, run:

```bash
python train.py
```

The training script loads the dataset, builds the tokenizer, trains the model, evaluates test loss during training, and saves checkpoints.

The main checkpoints are:

```text
qa_transformer_best_checkpoint.pt    # Best checkpoint based on test loss
qa_transformer_final_checkpoint.pt   # Final checkpoint after training
```

## Evaluation

To evaluate the model on the test split, run:

```bash
python evaluate.py
```

This reports:

```text
Test loss
Perplexity
```

In the project experiments, three model variants were compared:

| Model Variant                | Test Loss | Perplexity |
| ---------------------------- | --------: | ---------: |
| Baseline full-sequence model |    5.4654 |     236.37 |
| Dropout full-sequence model  |    4.1407 |      62.85 |
| Answer-only loss model       |    5.0877 |     162.02 |

The dropout-regularized full-sequence model achieved the best quantitative performance.

## Generation

To generate answers from question prompts, run:

```bash
python generate.py
```

Example prompt:

```text
Question: What is logistic regression?
Answer:
```

Example generated answer:

```text
logistic regression is a method for classification that outputs the probability of a target variable belonging to a certain class.
```

During generation, the model is given the full question and the `Answer:` marker. It then generates the answer one token at a time. The generation script uses top-k sampling with temperature.

## Attention Visualization

To visualize attention scores, run:

```bash
python visualize_attention.py
```

This creates an attention map from a selected layer and attention head. The expected pattern is lower triangular because the causal mask prevents tokens from attending to future tokens.

The attention visualization helps verify that the decoder-only Transformer is following the autoregressive language modeling rule.

## Plotting Results

To plot the training loss curve, run:

```bash
python plot_training_loss.py
```

To plot test loss and perplexity comparisons across model variants, run:

```bash
python plot_evaluation_comparison.py
```

These scripts generate figures for the project report and presentation.

## Main Results

The main findings of the project are:

1. A small decoder-only Transformer can learn the basic Q&A format from a limited machine learning Q&A dataset.
2. Dropout regularization improved generalization, reducing test loss from 5.4654 to 4.1407 and perplexity from 236.37 to 62.85.
3. Answer-only loss was conceptually closer to conditional Q&A generation, but it performed worse than full-sequence loss on this small dataset.
4. Attention visualization showed a lower-triangular pattern, confirming that causal masking worked correctly.
5. The model generated machine-learning-related answers, but generation quality was limited by the small dataset, simple word-level tokenizer, small model size, and lack of pretraining.

## Limitations

This project has several limitations. The dataset is small, the tokenizer is a simple word-level tokenizer, and the model is trained from scratch without pretrained language knowledge. The model is also relatively small, with a hidden dimension of 128 and four decoder layers. As a result, the generated answers are not always complete or reliable compared with large pretrained language models.

## Future Work

Future improvements could include using a BPE tokenizer, training on a larger and more diverse Q&A dataset, adding early stopping and best-checkpoint selection, tuning model size and dropout rate, using learning-rate scheduling, and comparing greedy decoding with top-k or top-p sampling. A pretrained decoder-only model could also be fine-tuned as a separate comparison.

## References

[1] A. Vaswani et al., “Attention Is All You Need,” Advances in Neural Information Processing Systems, vol. 30, 2017.

[2] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, “Language Models are Unsupervised Multitask Learners,” OpenAI, 2019.

[3] Hugging Face, “mjphayes/machine_learning_questions,” Hugging Face Datasets. [Online]. Available: https://huggingface.co/datasets/mjphayes/machine_learning_questions. [Accessed: Jun. 2026].

[4] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, “Dropout: A Simple Way to Prevent Neural Networks from Overfitting,” Journal of Machine Learning Research, vol. 15, pp. 1929–1958, 2014.

[5] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” arXiv:1412.6980, 2014.

[6] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” Advances in Neural Information Processing Systems, vol. 32, 2019.
