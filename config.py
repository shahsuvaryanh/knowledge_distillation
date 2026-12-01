SEED = 42
CPU_THREADS = 2
DATA_DIR = "./data"
BATCH_SIZE = 256
TEACHER_EPOCHS = 3
STUDENT_EPOCHS = 3
TEACHER_LEARNING_RATE = 0.001
STUDENT_LEARNING_RATE = 0.001
TEMPERATURES = (1.0, 2.5, 3.0, 4.0, 8.0)
HARD_WEIGHT = 0.40
SOFT_WEIGHT = 0.60
HELD_OUT_DIGIT = 3
STUDENT_WIDTH = 64

from copy import deepcopy
from hashlib import sha256

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.datasets import MNIST

assert 0 <= HELD_OUT_DIGIT <= 9
assert TEMPERATURES and len(set(TEMPERATURES)) == len(TEMPERATURES)
assert all(temperature > 0 for temperature in TEMPERATURES)
assert HARD_WEIGHT > 0 and SOFT_WEIGHT > 0 and abs(HARD_WEIGHT + SOFT_WEIGHT - 1) < 1e-9
assert min(CPU_THREADS, BATCH_SIZE, TEACHER_EPOCHS, STUDENT_EPOCHS) > 0


def initialize():
    torch.set_num_threads(CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)

    print(f"CPU | PyTorch {torch.__version__} | torchvision {torchvision.__version__}")
    print(f"Seed {SEED} | Temperatures {TEMPERATURES}")
    print(f"Distillation hard / soft weights: {HARD_WEIGHT:.2f} / {SOFT_WEIGHT:.2f}")
