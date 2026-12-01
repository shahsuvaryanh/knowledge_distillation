from config import *

def train_students(train, all_indices, filtered_indices, teacher, frozen_teacher):
    torch.manual_seed(SEED + 1)
    one_hidden_student = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, STUDENT_WIDTH),
        nn.ReLU(),
        nn.Linear(STUDENT_WIDTH, 10),
    )
    two_hidden_student = nn.Sequential(
        nn.Flatten(),
        deepcopy(one_hidden_student[1]),
        nn.ReLU(),
        nn.Linear(STUDENT_WIDTH, STUDENT_WIDTH),
        nn.ReLU(),
        deepcopy(one_hidden_student[-1]),
    )
    initial_students = {1: one_hidden_student, 2: two_hidden_student}
    for depth, model in initial_students.items():
        parameters = sum(parameter.numel() for parameter in model.parameters())
        print(f"{depth} hidden layer(s) | {parameters:,} parameters")

    students = {}
    for training_set, eligible_indices in (
        ("Digit held out", filtered_indices),
        ("All digits", all_indices),
    ):
        models = {
            (depth, temperature): deepcopy(initial_student)
            for depth, initial_student in initial_students.items()
            for temperature in (None, *TEMPERATURES)
        }
        for (depth, temperature), model in models.items():
            assert all(
                torch.equal(initial, current)
                for initial, current in zip(initial_students[depth].parameters(), model.parameters())
            )
        optimizers = {
            setting: torch.optim.Adam(model.parameters(), lr=STUDENT_LEARNING_RATE)
            for setting, model in models.items()
        }
        student_order = torch.Generator().manual_seed(SEED + 2)
        order_checks = {setting: sha256() for setting in models}
        steps = dict.fromkeys(models, 0)
        teacher_images = 0
        teacher_held_out_images = 0

        for epoch in range(STUDENT_EPOCHS):
            shuffled_indices = eligible_indices[torch.randperm(len(eligible_indices), generator=student_order)]
            assert torch.equal(shuffled_indices.sort().values, eligible_indices)

            for indices in shuffled_indices.split(BATCH_SIZE):
                images = train.data[indices].unsqueeze(1).float() / 255
                labels = train.targets[indices]
                held_out_count = (labels == HELD_OUT_DIGIT).sum().item()
                if training_set == "Digit held out":
                    assert held_out_count == 0

                with torch.no_grad():
                    teacher_logits = teacher(images)
                teacher_images += len(labels)
                teacher_held_out_images += held_out_count

                teacher_targets = {
                    temperature: F.softmax(teacher_logits / temperature, dim=1)
                    for temperature in TEMPERATURES
                }
                for setting, model in models.items():
                    depth, temperature = setting
                    optimizer = optimizers[setting]
                    optimizer.zero_grad()
                    logits = model(images)
                    hard_loss = F.cross_entropy(logits, labels)
                    loss = hard_loss

                    if temperature is not None:
                        soft_loss = F.kl_div(
                            F.log_softmax(logits / temperature, dim=1),
                            teacher_targets[temperature],
                            reduction="batchmean",
                        ) * temperature**2
                        loss = HARD_WEIGHT * hard_loss + SOFT_WEIGHT * soft_loss

                    loss.backward()
                    optimizer.step()
                    order_checks[setting].update(indices.numpy().tobytes())
                    steps[setting] += 1

        order_digests = {check.hexdigest() for check in order_checks.values()}
        expected_steps = STUDENT_EPOCHS * ((len(eligible_indices) + BATCH_SIZE - 1) // BATCH_SIZE)
        assert len(order_digests) == 1
        assert all(count == expected_steps for count in steps.values())
        assert teacher_images == STUDENT_EPOCHS * len(eligible_indices)
        expected_held_out = STUDENT_EPOCHS * (train.targets[eligible_indices] == HELD_OUT_DIGIT).sum().item()
        assert teacher_held_out_images == expected_held_out
        assert training_set != "Digit held out" or teacher_held_out_images == 0

        print(training_set)
        print(f"  Matched initialization within each depth and batch order across all students | {expected_steps:,} updates per student")
        print(f"  Shared sample-order SHA-256: {next(iter(order_digests))}")
        print(f"  Teacher inputs labeled {HELD_OUT_DIGIT}: {teacher_held_out_images:,}/{teacher_images:,}")
        students[training_set] = models

    assert not teacher.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in teacher.parameters())
    assert all(torch.equal(value, frozen_teacher[name]) for name, value in teacher.state_dict().items())
    return students
