"""Streamlit UI only. Sorting lives in rules.py and llm.py, scoring in evaluate.py."""
import uuid
from datetime import datetime

import streamlit as st

import evaluate
import llm
import prompts
import reviews
import rules

REVIEW_LABELS = ("fraud", rules.UNSURE)

st.set_page_config(page_title="Bank message sorter")
st.title("Bank message sorter")
st.write(
    "Sorts bank customer messages into **billing**, **account** or **fraud**, and sends risky ones "
    "to a person. It compares two ways of sorting: keyword rules and an LLM."
)

# Results live in session_state so a Streamlit rerun only redraws them.
st.session_state.setdefault("last", None)      # latest "Try it" result
st.session_state.setdefault("reports", {})     # test set -> version name -> eval report
st.session_state.setdefault("review", [])      # messages sent to human review


with st.sidebar:
    st.header("LLM settings")
    model = st.selectbox("Model", llm.MODELS, index=llm.MODELS.index(llm.DEFAULT_MODEL))
    prompt_version = st.selectbox(
        "Prompt version", list(prompts.PROMPTS),
        index=list(prompts.PROMPTS).index(prompts.DEFAULT_VERSION),
        format_func=lambda v: f"{v}: {prompts.PROMPTS[v]['name']}",
    )
    ignore_cache = st.checkbox("Ignore cache", help="Ask Groq again even if this message was sorted before.")
    limits_box = st.empty()


def show_limits():
    """Redraw the limits panel. It reads saved numbers and never calls Groq."""
    limits = llm.read_limits(model)
    with limits_box.container():
        st.subheader("Groq limits")
        if limits:
            left, total = limits["requests_left"], limits["requests_limit"]
            st.metric("Daily requests left", f"{left} of {total}")
            st.progress(min(left / total, 1.0) if total else 0.0)
            if limits["full_at"] > datetime.now().astimezone():
                st.caption(f"Full again by {limits['full_at']:%d %b, %H:%M}")
            else:
                st.caption("Should be full again by now. The next LLM call will update this.")
            st.write(f"Tokens per minute: **{limits['tokens_per_minute']:,}**")
            st.caption(f"From Groq's reply, {limits['read_at']:%d %b %Y, %H:%M}")
        else:
            st.write("Daily requests left: **not known yet**")
            st.caption("No reply from this model saved yet. Send it a new message to see the number. "
                       "Cached results don't count.")
        st.divider()
        for name, value in llm.DOCS_LIMITS.items():
            st.write(f"{name}: **{value:,}**")
        st.caption("From Groq's docs. Replies don't include these.")


show_limits()

# The LLM is only ever called through these functions, inside a button click.
VERSIONS = {
    "Rules": rules.classify,
    "LLM": lambda message: llm.classify(message, model, ignore_cache, prompt_version),
}


def full_name(version):
    return f"LLM ({model.split('/')[-1]}, prompt {prompt_version})" if version == "LLM" else version


def send_to_review(result, why):
    st.session_state.review.append({**result, "id": uuid.uuid4().hex, "why": why})


def report_wrong(result):
    """Send a message to review even though the app didn't flag it."""
    result["reported"] = True
    send_to_review(result, "Reported as wrong in Try it")


def resolve(item, final_label):
    """Save the decision and take the message off the waiting list."""
    reviews.save(item["message"], item["label"], final_label, item["version"])
    st.session_state.review.remove(item)


def pick_golden(label, key):
    """Show a picker of the golden*.csv files. Return the chosen file's name and rows."""
    paths = {path.name: path for path in sorted(evaluate.GOLDEN_PATH.parent.glob("golden*.csv"))}
    name = st.selectbox(label, list(paths), index=list(paths).index(evaluate.GOLDEN_PATH.name), key=key)
    return name, evaluate.load_golden(paths[name])


def about_tab():
    st.subheader("What it sorts messages into")
    meanings = {
        "billing": "Fees, charges, interest, statements, bills, repayments and instalments.",
        "account": "Logging in, personal details, cards, and opening or closing an account.",
        "fraud": "Activity the customer didn't do, possible scams and suspicious contact.",
        rules.UNSURE: "Not enough information to choose one of the other three.",
    }
    columns = [*st.columns(2), *st.columns(2)]
    for column, (label, meaning) in zip(columns, meanings.items()):
        with column.container(border=True, height="stretch"):
            st.write(f"**{label.capitalize()}**")
            st.write(meaning)
            if label in REVIEW_LABELS:
                st.write(":red[**Goes to Human review**]")

    st.subheader("How it works")
    steps = {
        "1. A message comes in": "A customer writes to the bank, in any style, including typos and Manglish.",
        "2. It gets a label": "Rules looks for keywords, and the LLM reads the whole message. "
                              "Each picks billing, account, fraud or unsure.",
        "3. Risky ones go to a person": "Anything labelled fraud or unsure goes to Human review, "
                                        "where someone approves or changes it.",
    }
    for column, (title, text) in zip(st.columns(3), steps.items()):
        with column.container(border=True, height="stretch"):
            st.write(f"**{title}**")
            st.write(text)
    st.caption("This is a learning project. Messages sorted with the LLM are sent to Groq, "
               "so don't enter real customer data.")


def try_it_tab():
    with st.form("try_it"):
        message = st.text_area("Customer message")
        version = st.radio("Version", list(VERSIONS), horizontal=True)
        submitted = st.form_submit_button("Sort message", type="primary")

    if submitted:
        if not message.strip():
            st.session_state.last = None
            st.warning("Type a message first.")
        else:
            with st.spinner("Sorting..."):
                result = VERSIONS[version](message.strip())
            show_limits()
            result = {"message": message.strip(), "version": full_name(version), **result}
            st.session_state.last = result
            if result["label"] in REVIEW_LABELS:
                send_to_review(result, "Flagged by the app")

    show_last_result()
    show_prompt()


def show_prompt():
    """Show the notes and full text of the prompt version picked in the sidebar."""
    prompt = prompts.PROMPTS[prompt_version]
    with st.expander(f"LLM prompt in use: {prompt_version}: {prompt['name']}", expanded=True):
        st.write(f"**Written:** {prompt['written']}")
        st.write(f"**What changed:** {prompt['changed']}")
        st.write(f"**Why:** {prompt['why']}")
        st.code(prompt["text"], language=None, wrap_lines=True)


def show_last_result():
    last = st.session_state.last
    if not last:
        return
    if last["error"]:
        st.error(last["error"])
        return
    needs_review = last["label"] in REVIEW_LABELS
    label, latency, review = st.columns(3)
    label.metric("Label", last["label"])
    latency.metric("Latency", evaluate.milliseconds(last["latency_s"]))
    review.metric("Human review", "Yes" if needs_review else "No")
    cached = " (cached result, with the latency of the original call)" if last.get("cached") else ""
    st.caption(f"{last['version']}{cached}")
    st.text(last["message"])
    if last.get("reported"):
        st.success("Sent to Human review.")
    elif not needs_review:
        st.button("This label is wrong", on_click=report_wrong, args=(last,),
                  help="Sends the message to Human review, even though it wasn't flagged.")


def show_report(name, report):
    st.subheader(name)
    if report["passed"]:
        st.success("PASS")
    else:
        st.error("FAIL: " + "; ".join(report["reasons"]))

    accuracy, latency, cost = st.columns(3)
    accuracy.metric("Accuracy", evaluate.percent(report["accuracy"]))
    latency.metric("Average latency", evaluate.milliseconds(report["avg_latency_s"]))
    cost.metric("Cost per message", evaluate.dollars(report["avg_cost_usd"]))
    for column, (label, value) in zip(st.columns(3), report["recall"].items()):
        column.metric(f"Recall: {label}", evaluate.percent(value))

    st.write(f"**Misses ({len(report['misses'])} of {report['scored']})**")
    if report["misses"]:
        st.table(report["misses"])
    if report["errors"]:
        st.write(f"**Failed calls ({len(report['errors'])}), not counted as predictions**")
        st.table(report["errors"])
    if report["cached"]:
        st.caption(f"{report['cached']} of {report['total']} results came from the cache.")


def show_comparison(reports):
    st.subheader("Side by side")
    st.table([
        {
            "Version": name,
            "Result": "PASS" if r["passed"] else "FAIL",
            "Accuracy": evaluate.percent(r["accuracy"]),
            **{f"Recall: {label}": evaluate.percent(value) for label, value in r["recall"].items()},
            "False alarms": "{} of {}".format(*r["false_alarms"]),
            "Average latency": evaluate.milliseconds(r["avg_latency_s"]),
            "Cost per message": evaluate.dollars(r["avg_cost_usd"]),
            "Failed calls": len(r["errors"]),
        }
        for name, r in reports.items()
    ])


def show_requests_needed(golden):
    """Say how many requests an LLM run needs, and warn if too few are left."""
    messages = [row["message"] for row in golden]
    needed = len(messages) if ignore_cache else llm.count_uncached(messages, model, prompt_version)
    limits = llm.read_limits(model)
    if needed == 0:
        st.info(f"All {len(messages)} results are cached. This run uses no requests.")
    elif not limits or limits["full_at"] <= datetime.now().astimezone():
        st.info(f"Needs {needed} new requests. The number left will show after the next LLM call.")
    elif needed > limits["requests_left"]:
        st.warning(
            f"**Needs {needed} new requests, but only {limits['requests_left']} were left at "
            f"{limits['read_at']:%H:%M}.** Any that don't fit would show as failed calls, so the run couldn't pass."
        )
    else:
        minutes = max(1, round(needed * 7.5 / 60))
        st.info(f"Needs {needed} new requests, and {limits['requests_left']} are left. Takes about {minutes} min.")


def show_prompt_versions(test_set):
    st.subheader("Prompt versions compared")
    saved = evaluate.load_prompt_results()
    rows = []
    for version in prompts.PROMPTS:
        for name in llm.MODELS:
            result = saved.get((version, name, test_set), {})
            rows.append({
                "Prompt": version,
                "Model": name.split("/")[-1],
                "Result": result.get("result", "Not run yet"),
                "Accuracy": result.get("accuracy", "–"),
                "Fraud caught": result.get("fraud_caught", "–"),
                "False alarms": result.get("false_alarms", "–"),
                "Run on": result.get("run_on", "–"),
            })
    st.table(rows)
    st.caption("False alarms are billing or account messages sorted as fraud. "
               "The latest complete run of each is saved in prompt_results.csv.")


def evaluation_tab():
    st.write(
        f"PASS needs accuracy of at least {evaluate.MIN_ACCURACY:.0%} "
        f"and fraud recall of {evaluate.MIN_FRAUD_RECALL:.0%}. “Unsure” counts as a miss."
    )
    test_set, golden = pick_golden("Golden set", key="eval_golden")
    reports = st.session_state.reports.setdefault(test_set, {})
    st.caption(f"{len(golden)} messages. LLM calls are spaced to fit the free limit. "
               "Don't click anything else while a run is in progress.")
    for version, classify in VERSIONS.items():
        clicked = st.button(f"Run eval: {full_name(version)}", key=f"eval_{version}")
        if version == "LLM":
            requests_box = st.empty()
            with requests_box.container():
                show_requests_needed(golden)
        if clicked:
            bar = st.progress(0.0, text="Starting...")

            def on_progress(done, total):
                bar.progress(done / total, text=f"{done} of {total}")
                if version == "LLM":
                    show_limits()

            results = evaluate.run(classify, golden, on_progress)
            bar.empty()
            reports[full_name(version)] = evaluate.score(results)
            if version == "LLM":
                evaluate.save_prompt_result(reports[full_name(version)], prompt_version, model, test_set)
                with requests_box.container():
                    show_requests_needed(golden)

    if len(reports) > 1:
        show_comparison(reports)
    for name, report in reports.items():
        show_report(name, report)
    show_prompt_versions(test_set)


def review_tab():
    items = st.session_state.review
    st.subheader(f"Waiting for review ({len(items)})")
    if not items:
        st.info("Nothing to review. Messages sorted as fraud or unsure in “Try it” appear here, "
                "and so do any you report as wrong.")
    for item in items:
        with st.container(border=True):
            st.text(item["message"])
            st.caption(f"{item['version']} said: {item['label']}. {item['why']}.")
            approve, choose, change = st.columns(3, vertical_alignment="bottom")
            unsure = item["label"] == rules.UNSURE
            approve.button(
                "Approve", key=f"approve_{item['id']}", on_click=resolve, args=(item, item["label"]),
                disabled=unsure, help="Pick a label instead: “unsure” can't be final." if unsure else None,
            )
            options = [label for label in rules.LABELS if label != item["label"]]
            new_label = choose.selectbox("New label", options, key=f"label_{item['id']}")
            change.button("Change label", key=f"change_{item['id']}", on_click=resolve, args=(item, new_label))

    saved = reviews.load()
    st.subheader(f"Saved decisions ({len(saved)})")
    if saved:
        right = sum(r["app_said"] == r["final_label"] for r in saved)
        st.write(f"The app was right on **{right} of {len(saved)}** reviewed messages.")
        st.caption("This only covers flagged or reported messages, so it isn't the app's overall accuracy.")
        st.table([
            {
                "Date": r["date"],
                "Message": r["message"],
                "App said": r["app_said"],
                "Final label": r["final_label"] if r["app_said"] == r["final_label"] else f"**{r['final_label']}**",
                "Sorted by": r["sorted_by"],
            }
            for r in saved
        ])
    else:
        st.info("No decisions saved yet. Approve or change a message above.")
    st.caption("Saved in reviews.csv on this computer, so decisions stay after a refresh or restart. "
               "Messages still waiting are cleared.")


def golden_set_tab():
    name, golden = pick_golden("File", key="view_golden")
    counts = {"all": len(golden), **{label: sum(r["label"] == label for r in golden) for label in rules.LABELS}}
    # The file name is in the keys, so the filter and search start fresh for each file.
    label = st.segmented_control(
        "Label", list(counts), default="all", required=True, key=f"view_label_{name}",
        format_func=lambda choice: f"{choice.capitalize() if choice == 'all' else choice} ({counts[choice]})",
    )
    search = st.text_input("Search messages", key=f"view_search_{name}").strip().lower()
    rows = [
        {"Message": r["message"], "Label": r["label"], "Trap": (r.get("trap") or "–").replace("_", " ")}
        for r in golden
        if label in ("all", r["label"]) and search in r["message"].lower()
    ]
    if rows:
        with st.container(height=700 if len(rows) > 12 else "content", border=False):
            st.table(rows)
    else:
        st.info("No messages match.")
    st.caption(f"Showing {len(rows)} of {len(golden)}. Read only: to change a label, edit {name}.")


tabs = st.tabs(["About", "Try it", "Evaluation", "Human review", "Golden set"])
for tab, render in zip(tabs, (about_tab, try_it_tab, evaluation_tab, review_tab, golden_set_tab)):
    with tab:
        render()
