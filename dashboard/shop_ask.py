"""The customer's page. It only shows what customer_view() returns, so a held draft can't appear here."""

import streamlit as st

import shop
from src.support.desk import LONGEST_QUESTION, customer_view

desk = shop.desk()
st.title("Ask the shop")
st.write("This is what a customer sees. The shop, its help pages and its customers are made up.")


def ask(question: str) -> None:
    with st.spinner("Looking for an answer. On a machine with no GPU, this can take half a minute."):
        st.session_state.setdefault("asked", []).append(desk.ask(question))


if desk.writer.saved:
    st.info("No local model is running, so the assistant's words are saved ones. "
            "The word search, the rules, the review and the history are live.")
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    picked = left.selectbox("Pick a question", shop.examples())
    if right.button("Ask", type="primary", width="stretch"):
        ask(picked)
else:
    typed = st.chat_input("Ask about returns, shipping, warranty or your account", max_chars=LONGEST_QUESTION)
    if typed and typed.strip():
        ask(typed)

asked = st.session_state.get("asked", [])
for number in reversed(asked):
    ticket = desk.ticket(number)
    seen = customer_view(ticket)
    with st.chat_message("user"):
        st.text(ticket["question"])
    with st.chat_message("assistant"):
        if seen["note"]:
            st.text(seen["note"])
        st.text(seen["text"])
        if ticket["decision"]:
            st.caption("Checked by a person")
if any(customer_view(desk.ticket(n))["status"] != "answered" for n in asked):
    st.button("Check for a reply")
    st.caption("To play the reviewer, open the Review page from the menu.")
