"""Streamlit UI only. Sorting lives in rules.py and llm.py, scoring in evaluate.py."""
import streamlit as st

import evaluate
import llm
import rules

REVIEW_LABELS = ("fraud", rules.UNSURE)

st.set_page_config(page_title="Bank message sorter")
st.title("Bank message sorter")

# Results live in session_state so a Streamlit rerun only redraws them.
st.session_state.setdefault("last", None)      # latest "Try it" result
st.session_state.setdefault("reports", {})     # version name -> eval report
st.session_state.setdefault("review", [])      # messages sent to human review


with st.sidebar:
    st.header("LLM settings")
    model = st.selectbox("Model", llm.MODELS, index=llm.MODELS.index(llm.DEFAULT_MODEL))
    ignore_cache = st.checkbox("Ignore cache", help="Ask Groq again even if this message was sorted before.")
    st.caption("Groq's free tier allows 10 requests a minute and 100 a day per model.")

# The LLM is only ever called through these functions, inside a button click.
VERSIONS = {
    "Rules": rules.classify,
    "LLM": lambda message: llm.classify(message, model, ignore_cache),
}


def full_name(version):
    return f"LLM ({model.split('/')[-1]})" if version == "LLM" else version


def resolve(item, final_label):
    item["final"] = final_label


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
            result = {"message": message.strip(), "version": full_name(version), **result}
            st.session_state.last = result
            if result["label"] in REVIEW_LABELS:
                st.session_state.review.append({**result, "final": None})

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
            "Average latency": evaluate.milliseconds(r["avg_latency_s"]),
            "Cost per message": evaluate.dollars(r["avg_cost_usd"]),
            "Failed calls": len(r["errors"]),
        }
        for name, r in reports.items()
    ])


def evaluation_tab():
    st.write(
        f"PASS needs accuracy of at least {evaluate.MIN_ACCURACY:.0%} "
        f"and fraud recall of {evaluate.MIN_FRAUD_RECALL:.0%}. “Unsure” counts as a miss."
    )
    st.caption("An LLM run takes about 4 minutes, because calls are spaced to fit the free limit. "
               "Don't click anything else while it runs.")
    for version, classify in VERSIONS.items():
        if st.button(f"Run eval: {full_name(version)}", key=f"eval_{version}"):
            bar = st.progress(0.0, text="Starting...")
            results = evaluate.run(
                classify, evaluate.load_golden(),
                on_progress=lambda done, total: bar.progress(done / total, text=f"{done} of {total}"),
            )
            bar.empty()
            st.session_state.reports[full_name(version)] = evaluate.score(results)

    reports = st.session_state.reports
    if len(reports) > 1:
        show_comparison(reports)
    for name, report in reports.items():
        show_report(name, report)


def review_tab():
    items = st.session_state.review
    if not items:
        st.info("Nothing to review yet. Messages sorted as fraud or unsure in “Try it” appear here.")
    for i, item in enumerate(items):
        with st.container(border=True):
            st.text(item["message"])
            st.caption(f"{item['version']} said: {item['label']}")
            if item["final"]:
                st.success(f"Reviewed. Final label: {item['final']}")
                continue
            approve, choose, change = st.columns(3, vertical_alignment="bottom")
            unsure = item["label"] == rules.UNSURE
            approve.button(
                "Approve", key=f"approve_{i}", on_click=resolve, args=(item, item["label"]),
                disabled=unsure, help="Pick a label instead: “unsure” can't be final." if unsure else None,
            )
            options = [label for label in rules.LABELS if label != item["label"]]
            new_label = choose.selectbox("New label", options, key=f"label_{i}")
            change.button("Change label", key=f"change_{i}", on_click=resolve, args=(item, new_label))


tabs = st.tabs(["Try it", "Evaluation", "Human review"])
for tab, render in zip(tabs, (try_it_tab, evaluation_tab, review_tab)):
    with tab:
        render()
