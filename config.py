import torch


class Config:
    dataset_name = "mjphayes/machine_learning_questions"

    d_model = 128
    n_heads = 4
    n_layers = 4

    context_length = 256
    batch_size = 16
    learning_rate = 3e-4
    max_iters = 1000

    min_freq = 1
    dropout = 0.1

    device = "cuda" if torch.cuda.is_available() else "cpu"