"""All pages of the dashboard in one place.

    streamlit run dashboard/app.py
"""

import streamlit as st

st.navigation({
    "Shop workflow": [
        st.Page("shop_ask.py", title="Ask", default=True),
        st.Page("shop_review.py", title="Review"),
        st.Page("shop_history.py", title="History"),
        st.Page("shop_watch.py", title="Watch"),
    ],
    "Earlier study": [
        st.Page("study.py", title="Model study"),
        st.Page("review_queue.py", title="Review queue"),
    ],
}).run()
