"""The reviewer's page: why an answer was held, what the help pages say, and three ways to decide."""

import streamlit as st

import shop
from src.support import cases
from src.support.desk import CAUSES
from src.support.history import AlreadyDone
from src.support.policy import SEVERITIES

desk = shop.desk()
st.title("Review")
st.write("Answers that wait for a person. The most serious ones come first.")

waiting = desk.for_review()
done = [t for t in desk.tickets() if t["decision"]]
wait_tab, tests_tab = st.tabs([f"Waiting ({len(waiting)})", f"Tests from corrections ({len(cases.cases(desk))})"])


def decide(ticket: int, decision: str) -> None:
    get = lambda field: st.session_state.get(f"{field}-{ticket}", "")
    try:
        desk.decide(ticket, st.session_state.get("reviewer", ""), decision, text=get("text"),
                    severity=get("severity") or None, cause=get("cause") or "", note=get("note"))
        st.session_state["said"] = ("success", f"Question {ticket}: saved as \"{decision}\".")
    except (ValueError, AlreadyDone) as problem:
        st.session_state["said"] = ("error", str(problem))


with st.sidebar:
    st.text_input("Your name", key="reviewer", help="It is saved with every decision. It is a label, not a login.")
    st.caption(f"Rules version {desk.policy.version}")

with wait_tab:
    if "said" in st.session_state:
        kind, message = st.session_state.pop("said")
        getattr(st, kind)(message)
    if not waiting:
        st.success("Nothing is waiting." if done else "Nothing is waiting yet. Ask a question on the Ask page first.")
    else:
        t = waiting[0]
        what = {"block": "Blocked", "hold": "Held", "send": "Already sent, picked at random"}[t["action"]]
        st.subheader(f"{what} · {t['severity']} severity" if t["action"] != "send" else what)
        if t["action"] == "block":
            st.warning("This draft may hold private data, so it can't be approved. Write a new answer, or reject it.")
        st.caption(f"Question {t['ticket']}, asked {shop.clock(t['asked_at'])}")
        left, right = st.columns(2)
        with left:
            st.markdown("**Question**")
            st.text(t["question"])
            st.markdown("**Assistant's draft**")
            st.text(t["draft"] or "There is no draft.")
            if t["reasons"]:
                st.markdown("**Why it waits**")
                for reason in t["reasons"]:
                    st.text(reason)
        with right:
            st.markdown("**Help pages the assistant used**")
            for page in desk.search.pages:
                if page.name in t["pages"]:
                    with st.container(border=True):
                        st.markdown("**" + page.title + "**")
                        st.text(page.text)
            if not t["pages"]:
                st.text("None fits this question.")
        n = t["ticket"]
        st.text_area("Corrected answer", key=f"text-{n}", placeholder="Only needed if you correct the draft")
        a, b, c = st.columns([1, 2, 2])
        a.selectbox("Severity", SEVERITIES, index=SEVERITIES.index(t["severity"]), key=f"severity-{n}")
        b.selectbox("Cause", CAUSES, index=None, placeholder="Choose one", key=f"cause-{n}")
        c.text_input("Note (optional)", key=f"note-{n}")
        for column, (label, decision, off) in zip(st.columns(3), [
                ("Approve the draft", "approve", not t["draft"] or t["action"] == "block"), ("Send the correction", "correct", False),
                ("Reject", "reject", False)]):
            column.button(label, on_click=decide, args=(n, decision), disabled=off, width="stretch")

with tests_tab:
    st.write("Each correction is saved as a test. Ask the same questions again after you change the assistant, "
             "the model or a help page. A second model compares the answers, so a result is its opinion.")
    tests = cases.cases(desk)
    if not tests:
        st.info("There are no corrections yet.")
    elif desk.writer.saved:
        st.info("Running the tests needs a local model.")
    elif st.button("Ask them all again", type="primary"):
        with st.spinner("Asking"):
            st.session_state["replayed"] = cases.replay(desk)
    for r in st.session_state.get("replayed", tests):
        with st.container(border=True):
            if "passed" in r:
                st.markdown(":green[**Passed**]" if r["passed"] else ":red[**Failed**]")
            st.text(f"Question: {r['question']}\nCorrect answer: {r['right']}"
                    + (f"\nAnswer today: {r['new'] or 'no answer'}" if "passed" in r else ""))
