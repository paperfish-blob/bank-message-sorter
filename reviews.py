"""Save and load human review decisions in reviews.csv.

Git ignores the file because it holds message text.
"""
import csv
from datetime import date
from pathlib import Path

REVIEWS_PATH = Path(__file__).with_name("reviews.csv")
FIELDS = ["date", "message", "app_said", "final_label", "sorted_by"]


def save(message, app_said, final_label, sorted_by):
    is_new = not REVIEWS_PATH.exists()
    with open(REVIEWS_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        if is_new:
            writer.writerow(FIELDS)
        writer.writerow([date.today().isoformat(), message, app_said, final_label, sorted_by])


def load():
    """Return every saved decision, newest first."""
    if not REVIEWS_PATH.exists():
        return []
    with open(REVIEWS_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))[::-1]
