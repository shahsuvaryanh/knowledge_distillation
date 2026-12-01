
from pathlib import Path

from config import initialize
from data import load_training_data
from teacher import train_teacher
from students import train_students
from evaluation import evaluate
from plots import make_plots

ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / 'outputs'
    output.mkdir(exist_ok=True)

    initialize()

    train, all_indices, filtered_indices = load_training_data()

    teacher, frozen_teacher = train_teacher(train)

    students = train_students(
        train, all_indices, filtered_indices,
        teacher, frozen_teacher
    )

    test, digit_total, results = evaluate(teacher, students)

    make_plots(test, digit_total, results, students, output)


if __name__ == '__main__':
    main()
