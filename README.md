# Bank message sorter

A small Streamlit app that sorts bank customer messages into **billing**, **account** or **fraud**. It compares two approaches: keyword rules and an LLM on Groq. This is a learning project, and all the messages are made up.

## Tabs

- **Try it**: type a message, pick Rules or LLM, and see the label, latency and whether it goes to human review.
- **Evaluation**: score each version against `golden.csv` and compare them side by side.
- **Human review**: approve or change the label of any "Try it" message sorted as fraud or unsure.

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

| Version | Result | Accuracy | Fraud recall | Average latency | Cost per 1,000 messages |
|---|---|---|---|---|---|
| Rules | FAIL | 66.7% | 30% | under 0.1 ms | $0 |
| LLM (gpt-oss-20b) | PASS | 100% | 100% | 618 ms | about $0.06 |
| LLM (gpt-oss-120b) | PASS | 100% | 100% | 542 ms | about $0.11 |

These come from one run per version on 31 December 2026, with costs at Groq's paid prices. The test set has only 30 messages, so 100% here doesn't mean the LLM never misses fraud.

## Run the eval from the command line

```bash
python evaluate.py                                    # Rules
python evaluate.py llm                                # LLM, gpt-oss-20b
python evaluate.py llm --model openai/gpt-oss-120b    # LLM, gpt-oss-120b
```

It exits with 0 on PASS and 1 on FAIL, so it can be used in CI. An uncached LLM run takes about 4 minutes, because calls are spaced to fit Groq's free limits. Results are cached in `.llm_cache.json`; add `--ignore-cache` to ask Groq again.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit screens |
| `rules.py` | Sorts by keywords |
| `llm.py` | Sorts with one LLM prompt, and handles rate limits and caching |
| `evaluate.py` | All the scoring logic |
| `golden.csv` | 30 labelled test messages, 10 per label |

Messages sorted with the LLM are sent to Groq, so don't enter real customer data.
