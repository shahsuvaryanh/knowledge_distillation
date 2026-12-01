from config import *
import matplotlib
matplotlib.use("Agg")

def make_plots(test, digit_total, results, students, output_dir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, constrained_layout=True)
    for ax, training_set in zip(axes, ("All digits", "Digit held out")):
        for depth, color in ((1, "tab:blue"), (2, "tab:orange")):
            accuracy = [100 * results[training_set, depth, t][1] / len(test) for t in TEMPERATURES]
            baseline = 100 * results[training_set, depth, None][1] / len(test)
            ax.plot(TEMPERATURES, accuracy, marker="o", linewidth=2,
                    label=f"{depth}-layer distilled", color=color)
            ax.axhline(baseline, linestyle="--", linewidth=1.5, alpha=0.8,
                       label=f"{depth}-layer hard-only", color=color)
        ax.set_title(training_set)
        ax.set_xlabel("Distillation temperature (T)")
        ax.set_xticks(TEMPERATURES)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Overall test accuracy (%)")
    fig.suptitle("Overall accuracy: temperature and student depth")
    fig.savefig(output_dir / "accuracy.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, constrained_layout=True)
    for ax, training_set in zip(axes, ("All digits", "Digit held out")):
        for depth, color in ((1, "tab:blue"), (2, "tab:orange")):
            recall = [100 * results[training_set, depth, t][0] / digit_total for t in TEMPERATURES]
            baseline = 100 * results[training_set, depth, None][0] / digit_total
            ax.plot(TEMPERATURES, recall, marker="o", linewidth=2,
                    label=f"{depth}-layer distilled", color=color)
            ax.axhline(baseline, linestyle="--", linewidth=1.5, alpha=0.8,
                       label=f"{depth}-layer hard-only", color=color)
        ax.set_title(training_set)
        ax.set_xlabel("Distillation temperature (T)")
        ax.set_xticks(TEMPERATURES)
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(f"Digit {HELD_OUT_DIGIT} recall (%)")
    fig.suptitle(f"Recall of digit {HELD_OUT_DIGIT}: temperature and student depth")
    fig.savefig(output_dir / "recall.png", dpi=150)
    plt.close(fig)

    import matplotlib.pyplot as plt

    actual_three = test.targets == HELD_OUT_DIGIT

    @torch.inference_mode()
    def precision_counts(model):
        model.eval()
        predictions = torch.cat([
            model(batch.unsqueeze(1).float() / 255).argmax(dim=1)
            for batch in test.data.split(BATCH_SIZE)
        ])
        predicted_three = predictions == HELD_OUT_DIGIT
        tp = (predicted_three & actual_three).sum().item()
        fp = (predicted_three & ~actual_three).sum().item()
        return tp, fp

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True,
                             constrained_layout=True)

    for ax, split in zip(axes, ("All digits", "Digit held out")):
        for depth, color in ((1, "tab:blue"), (2, "tab:orange")):
            scores = {}

            for temperature in (None, *TEMPERATURES):
                tp, fp = precision_counts(students[split][depth, temperature])
                precision = 100 * tp / (tp + fp) if tp + fp else float("nan")
                scores[temperature] = precision

                condition = "hard only" if temperature is None else f"T={temperature:g}"
                score = f"{precision:.2f}%" if tp + fp else "undefined"
                print(f"{split} | {depth} layer(s) | {condition}: "
                      f"{score} | {tp} true positives, {fp} false positives")

            ax.plot(TEMPERATURES, [scores[t] for t in TEMPERATURES],
                    marker="o", color=color, label=f"{depth}-layer distilled")

            if scores[None] == scores[None]:
                ax.axhline(scores[None], linestyle="--", color=color,
                           label=f"{depth}-layer hard-only")

        ax.set_title(split)
        ax.set_xlabel("Distillation temperature (T)")
        ax.set_xticks(TEMPERATURES)
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel(f"Digit-{HELD_OUT_DIGIT} precision (%)")
    fig.savefig(output_dir / "precision.png", dpi=150)
    plt.close(fig)
