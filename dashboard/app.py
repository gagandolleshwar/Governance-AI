"""Both pages of the dashboard in one place.

    streamlit run dashboard/app.py
"""

import streamlit as st

st.navigation([
    st.Page("study.py", title="Model study", default=True),
    st.Page("review_queue.py", title="Review queue"),
]).run()
