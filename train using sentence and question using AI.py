#!/usr/bin/env python3
"""Import question-and-answer examples from a CSV into Confucius's local memory.

Required CSV columns: question, answer
Optional columns: sentence, source_text, title, source, book, chapter

This is fully local: it does not call Gemini or any other online service.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
TRAINING_FILE = PROJECT_DIR / "confucius_training_data.csv"
TRAINING_COLUMNS = (
    "question",
    "answer",
    "sentence",
    "source_text",
    "title",
    "source",
    "book",
    "chapter",
)


def choose_input_file() -> Path:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as error:
        raise RuntimeError(
            "Provide a CSV path because the file picker is unavailable."
        ) from error

    root = tk.Tk()
    root.withdraw()
    try:
        selected = filedialog.askopenfilename(
            title="Choose Confucius question-and-answer CSV",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
    finally:
        root.destroy()

    if not selected:
        raise RuntimeError("No input CSV was selected.")
    return Path(selected)


def normalize_column_name(name: str) -> str:
    return re.sub(r"[\s-]+", "_", name.strip().lower())


def load_training_rows(input_path: Path) -> list[dict[str, str]]:
    with input_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames:
            raise ValueError(f"The input CSV has no header row: {input_path}")

        columns = {
            normalize_column_name(column): column
            for column in reader.fieldnames
            if column is not None
        }
        missing = [name for name in ("question", "answer") if name not in columns]
        if missing:
            raise ValueError(
                "CSV is missing required column(s): "
                + ", ".join(missing)
                + ". Required headers: question, answer."
            )

        rows = []
        invalid_rows = []
        for row_number, row in enumerate(reader, start=2):
            normalized = {
                normalize_column_name(key): (value or "").strip()
                for key, value in row.items()
                if key is not None
            }
            if not any(normalized.values()):
                continue

            question = normalized.get("question", "")
            answer = normalized.get("answer", "")
            if not question or not answer:
                invalid_rows.append(row_number)
                continue

            rows.append(
                {
                    "question": question,
                    "answer": answer,
                    "sentence": normalized.get("sentence", ""),
                    "source_text": normalized.get("source_text", ""),
                    "title": normalized.get("title", ""),
                    "source": normalized.get("source", ""),
                    "book": normalized.get("book", ""),
                    "chapter": normalized.get("chapter", ""),
                }
            )

        if invalid_rows:
            raise ValueError(
                "Every non-empty row needs both a question and an answer. "
                "Check CSV row(s): " + ", ".join(map(str, invalid_rows))
            )
        if not rows:
            raise ValueError("No question-and-answer rows were found in the CSV.")
        return rows


def row_key(row: dict[str, str]) -> tuple[str, str, str]:
    return tuple(
        row[field].strip().casefold()
        for field in ("question", "answer", "sentence")
    )


def read_existing_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    return load_training_rows(path)


def save_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8-sig",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as csv_file:
            temporary_path = Path(csv_file.name)
            writer = csv.DictWriter(csv_file, fieldnames=TRAINING_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Import local CSV question-and-answer examples for Confucius. "
            "No Gemini key or internet connection is used."
        )
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        type=Path,
        help="CSV file to import; opens a file picker if omitted.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace the local Confucius CSV instead of adding new examples.",
    )
    parser.add_argument(
        "--skip-force-train",
        action="store_true",
        help="Import examples without running AI_Trainer.py on quiz history.",
    )
    return parser.parse_args()


def run_force_training() -> None:
    trainer_path = PROJECT_DIR / "AI_Trainer.py"
    if not trainer_path.is_file():
        raise FileNotFoundError(f"Confucius trainer not found: {trainer_path}")

    print(
        "\nStarting Confucius force training from quiz history "
        "(user: all; mode: force)."
    )
    result = subprocess.run(
        [
            sys.executable,
            str(trainer_path),
            "--user",
            "all",
            "--mode",
            "force",
            "--non-interactive",
        ],
        cwd=str(PROJECT_DIR),
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "AI_Trainer.py failed with exit code "
            f"{result.returncode}. The CSV examples were imported, but "
            "quiz-history model training did not finish."
        )


def main() -> int:
    args = parse_args()
    input_path = (args.input_csv or choose_input_file()).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    if input_path == TRAINING_FILE.resolve():
        raise ValueError(
            "Choose an external CSV; the input cannot be the local training file."
        )

    imported_rows = load_training_rows(input_path)
    existing_rows = [] if args.replace else read_existing_rows(TRAINING_FILE)
    existing_keys = {row_key(row) for row in existing_rows}
    new_rows = []
    for row in imported_rows:
        key = row_key(row)
        if key not in existing_keys:
            new_rows.append(row)
            existing_keys.add(key)
    merged_rows = existing_rows + new_rows
    save_rows(TRAINING_FILE, merged_rows)

    if args.replace:
        print(f"Replaced local Confucius memory with {len(imported_rows)} examples.")
    else:
        print(
            f"Imported {len(new_rows)} new example(s); "
            f"skipped {len(imported_rows) - len(new_rows)} duplicate(s)."
        )
    print(f"Local examples available to Confucius: {len(merged_rows)}")
    print(f"Saved to: {TRAINING_FILE}")
    if args.skip_force_train:
        print("Force training skipped by request.")
    else:
        run_force_training()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileNotFoundError,
        RuntimeError,
        ValueError,
        OSError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
