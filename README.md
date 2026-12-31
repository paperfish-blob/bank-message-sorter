# Bank message sorter

A small Streamlit app that sorts bank customer messages into **billing**, **account** or **fraud**. It compares two approaches: keyword rules and an LLM on Groq. This is a learning project, and all the messages are made up.

## Tabs

- **Try it**: type a message, pick Rules or LLM, and see the label, latency and whether it goes to human review.
- **Evaluation**: score each version against a test set and compare them side by side. It also shows how many Groq requests a run needs before you start.
- **Human review**: approve or change the label of any "Try it" message sorted as fraud or unsure.

The sidebar has the model picker and Groq's limits. The number of daily requests left comes from Groq's latest reply, so it appears after your first LLM call.

## Setup

Tested with Python 3.12.

```bash
git clone https://github.com/paperfish-blob/bank-message-sorter.git
cd bank-message-sorter
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.sample .env
```

Add a free [Groq API key](https://console.groq.com/keys) to `.env`. Rules works without one. Then start the app:

```bash
streamlit run app.py
```

## Results

PASS means accuracy of at least 85% and fraud recall of 100%. "Unsure" counts as a miss.

**`golden.csv`**: 30 everyday messages, 10 per label

| Version | Result | Accuracy | Fraud recall |
|---|---|---|---|
| Rules | FAIL | 66.7% | 30% |
| LLM (gpt-oss-20b) | PASS | 100% | 100% |
| LLM (gpt-oss-120b) | PASS | 100% | 100% |

**`golden_hard.csv`**: 66 messages written to be difficult (26 fraud, 20 billing, 20 account)

| Version | Result | Accuracy | Fraud recall |
|---|---|---|---|
| Rules | FAIL | 27.3% | 0% |
| LLM (gpt-oss-20b) | FAIL | 65.2% | 19.2% |
| LLM (gpt-oss-120b) | FAIL | 77.3% | 57.7% |

Both models mostly miss fraud that the customer hasn't noticed, such as "Please set my transfer limit back to RM1,000. It's showing RM50,000 and I never touched it." Most of these get sorted as account or billing, so they would skip human review.

An LLM call takes about half a second. At Groq's paid prices, 1,000 messages cost about $0.06 with gpt-oss-20b and $0.12 with gpt-oss-120b. Rules is almost instant and free.

These scores come from one run per version on 31 December 2026. The hard set is a stress test, so its scores don't predict accuracy on everyday messages.

## Run the eval from the command line

```bash
python evaluate.py                                    # Rules
python evaluate.py llm                                # LLM, gpt-oss-20b
python evaluate.py llm --model openai/gpt-oss-120b    # LLM, gpt-oss-120b
python evaluate.py llm --golden golden_hard.csv       # LLM, hard test set
```

It exits with 0 on PASS and 1 on FAIL, so it can be used in CI. An uncached LLM run takes about 4 minutes on `golden.csv` and 8 on `golden_hard.csv`, because calls are spaced to fit Groq's free limits. Results are cached in `.llm_cache.json`; add `--ignore-cache` to ask Groq again.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit screens |
| `rules.py` | Sorts by keywords |
| `llm.py` | Sorts with one LLM prompt, and handles rate limits and caching |
| `evaluate.py` | All the scoring logic |
| `golden.csv` | 30 everyday test messages with labels |
| `golden_hard.csv` | 66 difficult test messages with labels and the kind of trap each one uses |

Messages sorted with the LLM are sent to Groq, so don't enter real customer data.
