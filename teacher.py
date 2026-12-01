from config import *

def train_teacher(train):
    teacher = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
    teacher_optimizer = torch.optim.Adam(teacher.parameters(), lr=TEACHER_LEARNING_RATE)
    teacher_order = torch.Generator().manual_seed(SEED)

    teacher.train()
    for epoch in range(TEACHER_EPOCHS):
        loss_sum = 0.0
        for indices in torch.randperm(len(train), generator=teacher_order).split(BATCH_SIZE):
            images = train.data[indices].unsqueeze(1).float() / 255
            labels = train.targets[indices]
            teacher_optimizer.zero_grad()
            loss = F.cross_entropy(teacher(images), labels)
            loss.backward()
            teacher_optimizer.step()
            loss_sum += loss.item() * len(indices)
        print(f"Teacher epoch {epoch + 1}/{TEACHER_EPOCHS} | loss {loss_sum / len(train):.4f}")

    teacher.eval()
    teacher.requires_grad_(False)
    teacher.zero_grad(set_to_none=True)
    frozen_teacher = deepcopy(teacher.state_dict())
    return teacher, frozen_teacher
