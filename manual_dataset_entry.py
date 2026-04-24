"""
manual_dataset_entry.py
-----------------------
Interactive helper to build a manually collected review dataset.

Usage:
    c:/python313/python.exe manual_dataset_entry.py
"""

import csv
from datetime import datetime
from pathlib import Path


OUTPUT_FILE = "reviews_manual.csv"
FIELDNAMES = [
    "Review_Text",
    "Rating",
    "Verified",
    "Date",
    "Label",
    "Source_URL",
    "Collector",
    "Collected_At",
    "Notes",
]


def ensure_output_file(path):
    file_path = Path(path)
    if not file_path.exists():
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()


def ask_rating():
    while True:
        raw = input("Rating (1-5, Enter to skip): ").strip()
        if raw == "":
            return ""
        try:
            rating = float(raw)
            if 1 <= rating <= 5:
                return rating
            print("  Enter a value from 1 to 5.")
        except ValueError:
            print("  Enter a numeric value, e.g. 4 or 4.5.")


def ask_verified():
    while True:
        raw = input("Verified purchase? (Yes/No, Enter to skip): ").strip().lower()
        if raw == "":
            return ""
        if raw in {"yes", "y"}:
            return "Yes"
        if raw in {"no", "n"}:
            return "No"
        print("  Enter Yes or No.")


def ask_label():
    while True:
        raw = input("Label (0 = genuine, 1 = fake): ").strip()
        if raw in {"0", "1"}:
            return int(raw)
        print("  Enter 0 or 1.")


def append_row(path, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerow(row)


def main():
    print("=" * 60)
    print(" Manual Dataset Entry Tool")
    print("=" * 60)
    print("Type review text and fill details.")
    print("Type 'done' as review text to finish.\n")

    ensure_output_file(OUTPUT_FILE)

    collector = input("Collector name/initials: ").strip() or "Unknown"
    default_source = input("Default source URL (optional): ").strip()

    total = 0
    while True:
        print("\n" + "-" * 60)
        review_text = input("Review text: ").strip()

        if review_text.lower() == "done":
            break
        if not review_text:
            print("  Review text cannot be empty.")
            continue

        source_url = input("Source URL (Enter for default): ").strip() or default_source
        rating = ask_rating()
        verified = ask_verified()
        review_date = input("Review date text (optional): ").strip()
        label = ask_label()
        notes = input("Notes (optional): ").strip()

        row = {
            "Review_Text": review_text,
            "Rating": rating,
            "Verified": verified,
            "Date": review_date,
            "Label": label,
            "Source_URL": source_url,
            "Collector": collector,
            "Collected_At": datetime.now().isoformat(timespec="seconds"),
            "Notes": notes,
        }
        append_row(OUTPUT_FILE, row)
        total += 1
        print(f"  Saved entry #{total}")

    print("\n" + "=" * 60)
    print(f"Saved {total} manual entries to '{OUTPUT_FILE}'.")
    print("You can use this file directly or copy its first 5 columns into reviews.csv.")
    print("=" * 60)


if __name__ == "__main__":
    main()
