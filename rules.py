"""Version 1: sort a message by keywords.

Every version exposes the same function:
    classify(message) -> {"label", "latency_s", "cost_usd", "error"}
"""
import re
import time

LABELS = ("billing", "account", "fraud")
UNSURE = "unsure"

KEYWORDS = {
    "fraud": [
        "fraud", "scam", "phishing", "hacked", "stolen", "stole", "suspicious",
        "unauthorised", "unauthorized", "not me", "wasnt me", "didnt make",
        "did not make", "never made", "dont recognise", "dont recognize",
        "clicked a link", "gave my otp", "money is gone", "money is missing",
    ],
    "billing": [
        "bill", "fee", "charge", "interest", "statement", "payment", "repayment",
        "paid", "refund", "instalment", "installment", "tax", "invoice", "waive",
        "outstanding", "overdue", "amount",
    ],
    "account": [
        "account", "password", "login", "log in", "address", "phone number",
        "email", "otp", "pin", "locked", "access", "app", "debit card",
        "open", "close", "joint",
    ],
}


def _count(text, words):
    """How many keywords appear as whole words (plurals and -d/-ed/-ing allowed)."""
    return sum(bool(re.search(rf"\b{re.escape(w)}(s|d|ed|ing)?\b", text)) for w in words)


def _pick_label(message):
    text = re.sub(r"['’]", "", message.lower())  # "didn't" -> "didnt"
    # Fraud wins outright: missing one costs more than a false alarm.
    if _count(text, KEYWORDS["fraud"]):
        return "fraud"
    billing = _count(text, KEYWORDS["billing"])
    account = _count(text, KEYWORDS["account"])
    if billing == account:  # a tie, or no keyword at all
        return UNSURE
    return "billing" if billing > account else "account"


def classify(message):
    start = time.perf_counter()
    label = _pick_label(message)
    return {
        "label": label,
        "latency_s": time.perf_counter() - start,
        "cost_usd": 0.0,
        "error": None,
    }
