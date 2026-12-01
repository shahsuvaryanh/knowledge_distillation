from config import *

def load_training_data():
    train = MNIST(DATA_DIR, train=True, download=True)
    all_indices = torch.arange(len(train))
    filtered_indices = all_indices[train.targets != HELD_OUT_DIGIT]

    assert len(train) == 60_000
    assert torch.equal(train.targets.unique(), torch.arange(10))
    assert not (train.targets[filtered_indices] == HELD_OUT_DIGIT).any()

    print(f"Full training set: {len(train):,} images")
    print(f"Filtered training set: {len(filtered_indices):,} images")
    print(f"Filtered label counts (digits 0–9): {train.targets[filtered_indices].bincount(minlength=10).tolist()}")
    return train, all_indices, filtered_indices
