# MNIST Knowledge Distillation

This project investigates how knowledge distillation and student network depth affect MNIST classification performance, particularly recognition of digit 3 when it is excluded from the student training data.

A CNN teacher is trained on the complete MNIST training set and then frozen. Students with one or two hidden layers are trained using either hard labels alone or a combination of hard labels and the teacher's soft predictions. All models are evaluated on the complete MNIST test set.

## Project structure

| File | Description |
| --- | --- |
| `main.py` | Entry point that runs the complete experiment. |
| `config.py` | Hyperparameters, random seeds and deterministic CPU settings. |
| `data.py` | Downloads MNIST and prepares the full and digit-3-excluded training sets. |
| `teacher.py` | Defines, trains and freezes the CNN teacher. |
| `students.py` | Defines and trains the student networks using hard labels and knowledge distillation. |
| `evaluation.py` | Evaluates overall accuracy and digit-3 recall. |
| `plots.py` | Calculates digit-3 precision and generates the result figures. |

## Requirements

- Python 3 with a compatible PyTorch version
- PyTorch (`torch`)
- torchvision
- Matplotlib

With a virtual environment activated, install the dependencies using:

```bash
python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && python -m pip install --no-cache-dir matplotlib
```

The CPU-only installation avoids unnecessary CUDA dependencies. The original notebook recorded PyTorch 2.14.1 and torchvision 0.29.2; exact numerical reproduction may depend on using the same compatible library versions and execution environment.

## Running the project

From the project directory, run:

```bash
python main.py
```

Alternatively, open `main.py` in PyCharm and select **Run**. The entry point imports the supporting modules and calls their functions automatically. No separate execution of the other files is needed.

MNIST is downloaded automatically on the first run into `data/` relative to the working directory. Internet access is required if the dataset is not already available locally.

## Experimental setup

| Setting | Value |
| --- | --- |
| Training / test images | 60,000 / 10,000 |
| Held-out digit | 3 |
| Teacher | CNN trained on all digits |
| Student architectures | One or two hidden layers, 64 units per layer |
| Student training sets | All digits; digit 3 excluded |
| Training conditions | Hard-label baseline and five distillation temperatures |
| Temperatures | 1, 2.5, 3, 4, 8 |
| Hard / soft loss weights | 0.40 / 0.60 |
| Optimizer | Adam |
| Learning rate | 0.001 for teacher and students |
| Batch size | 256 |
| Epochs | 3 for teacher and students |
| Random seed | 42 |
| Device | CPU |

The experiment trains one teacher and 24 students (2 architectures × 2 training sets × 6 training conditions). Students of the same depth start from matched initial weights, and batch order is shared within each training-set condition. The teacher remains frozen during student training.

The evaluation compares overall classification accuracy, recall for digit 3 and precision for digit 3. The deeper student has more parameters than the shallower student, so depth and parameter count are not isolated in this comparison. The test set was inspected during exploratory work in the original notebook.

## Outputs

Numerical results are printed in the terminal. The following figures are saved automatically in the `outputs/` directory next to `main.py`:

```text
outputs/
├── accuracy.png
├── recall.png
└── precision.png
```

All results and figures are calculated during execution. No saved reference results, TXT files, notebook files or pretrained models are required.

## Reproducibility

The Python modules preserve the original notebook's experimental settings and training and evaluation logic. Fixed seeds, deterministic PyTorch operations and matched student initialization are used to support reproducibility. Syntax, imports and reduced synthetic-data integration tests were checked during conversion. A complete real-MNIST rerun was not verified in the conversion environment because the dataset could not be downloaded. Exact numerical agreement with the original notebook is therefore not guaranteed across environments.
