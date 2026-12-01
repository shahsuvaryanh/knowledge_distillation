from config import *

def evaluate(teacher, students):
    test = MNIST(DATA_DIR, train=False, download=False)
    assert len(test) == 10_000

    digit_mask = test.targets == HELD_OUT_DIGIT
    digit_total = digit_mask.sum().item()
    assert digit_total > 0

    models = [("All digits", 0, None, teacher)]
    for training_set, split_students in students.items():
        for (depth, temperature), model in split_students.items():
            models.append((training_set, depth, temperature, model))

    results = {}
    with torch.inference_mode():
        for training_set, depth, temperature, model in models:
            model.eval()
            predictions = []
            for images in test.data.split(BATCH_SIZE):
                predictions.append(model(images.unsqueeze(1).float() / 255).argmax(dim=1))
            correct = torch.cat(predictions) == test.targets
            results[training_set, depth, temperature] = (
                (correct & digit_mask).sum().item(),
                correct.sum().item(),
            )

    teacher_digit, teacher_total = results["All digits", 0, None]
    print(f"Teacher | digit {HELD_OUT_DIGIT} recall {teacher_digit}/{digit_total} ({100 * teacher_digit / digit_total:.2f}%)"
          f" | accuracy {teacher_total}/{len(test)} ({100 * teacher_total / len(test):.2f}%)")

    for training_set in students:
        print(f"\n{training_set}")
        print(f"{'Condition':<11} {'1-layer recall':>19} {'2-layer recall':>19} {'Δ recall pp':>11} "
              f"{'1-layer accuracy':>23} {'2-layer accuracy':>23} {'Δ accuracy pp':>13}")
        for temperature in (None, *TEMPERATURES):
            condition = "Hard only" if temperature is None else f"T = {temperature:g}"
            digit_one, total_one = results[training_set, 1, temperature]
            digit_two, total_two = results[training_set, 2, temperature]
            recall_one = f"{digit_one}/{digit_total} ({100 * digit_one / digit_total:.2f}%)"
            recall_two = f"{digit_two}/{digit_total} ({100 * digit_two / digit_total:.2f}%)"
            accuracy_one = f"{total_one}/{len(test)} ({100 * total_one / len(test):.2f}%)"
            accuracy_two = f"{total_two}/{len(test)} ({100 * total_two / len(test):.2f}%)"
            recall_change = 100 * (digit_two - digit_one) / digit_total
            accuracy_change = 100 * (total_two - total_one) / len(test)
            print(f"{condition:<11} {recall_one:>19} {recall_two:>19} {recall_change:>+11.2f} "
                  f"{accuracy_one:>23} {accuracy_two:>23} {accuracy_change:>+13.2f}")
    return test, digit_total, results
