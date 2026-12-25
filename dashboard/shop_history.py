"""Everything that happened to one question, in order."""

import json

import streamlit as st

import shop

WHAT = {
    "asked": "The customer asked", "drafted": "The assistant wrote a draft", "checked": "The checks read it",
    "ruled": "The rules decided", "reviewed": "A person decided", "replayed": "It was asked again as a test",
}

desk = shop.desk()
st.title("History")
st.write("Every step is added as a new line. The database refuses to change or delete one.")
tickets = {t["ticket"]: t for t in reversed(desk.tickets())}
if not tickets:
    st.info("There is no history yet. Ask a question on the Ask page first.")
    st.stop()

number = st.selectbox("Question", list(tickets), format_func=lambda n: f"{n}: {tickets[n]['question']}")
for line in desk.history.lines(number):
    d = line["data"]
    with st.container(border=True):
        st.markdown(f"**{WHAT.get(line['step'], line['step'])}**")
        st.caption(f"{shop.clock(line['at'])} · by {line['who']}")
        if line["step"] == "asked":
            st.text(d["question"])
        elif line["step"] == "drafted" and "text" in d:
            st.text(d["text"] or "It found no answer.")
            if "model" in d:
                st.caption(f"{d['model']} ({d['model_version']}), prompt {d['prompt_version']}, "
                           f"{d['read_tokens']} tokens read, {d['written_tokens']} written, {d['seconds']} s"
                           + (", saved reply" if d["saved"] else ""))
        elif line["step"] == "ruled":
            st.text(f"{d['action']}, {d['severity']} severity, rules version {d['policy_version']}"
                    + (", picked for a random check" if d["random_check"] else ""))
        elif line["step"] == "reviewed":
            st.text(f"{d['decision']}, {d['severity']} severity" + (f"\n{d['text']}" if d["text"] else "")
                    + (f"\nCause: {d['cause']}" if d["cause"] else "") + (f"\nNote: {d['note']}" if d["note"] else ""))
        elif line["step"] == "replayed":
            st.text(("Passed" if d["passed"] else "Failed") + f": {d['new'] or 'no answer'}")
        for finding in d.get("findings", []):
            st.text(f"Found: {finding['detail']}")
        if line["step"] == "checked" and not d["findings"]:
            st.text("Found nothing.")

st.download_button("Download this history", "\n".join(json.dumps(x, ensure_ascii=False) for x in
                                                       desk.history.lines(number)), f"question-{number}.jsonl")
