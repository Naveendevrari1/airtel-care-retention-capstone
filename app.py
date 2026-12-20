
import json
import streamlit as st
import pandas as pd

from guards import guard
from rag import (
    article_chunks,
    window_chunks,
    answer_question
)
from mock_llm import FALLBACK, REFUSAL


st.set_page_config(
    page_title="Airtel Care Console",
    page_icon="📞",
    layout="centered"
)


@st.cache_resource
def load_care_desk():
    kb = pd.read_csv("data/kb_articles.csv")

    with open("outputs/rag_choice.json") as f:
        choice = json.load(f)

    if choice["strategy"] == "article":
        chunks = article_chunks(kb)
    else:
        chunks = window_chunks(kb)

    return chunks, choice


def main():
    st.title("Airtel Care and Retention Desk")
    st.caption("Offline customer support console")

    if "history" not in st.session_state:
        st.session_state.history = []

    chunks, choice = load_care_desk()

    st.text_input(
        "Ask the care desk",
        key="question"
    )

    if st.button("Ask", key="ask"):
        question = st.session_state.question

        decision = guard(question)

        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)

        else:
            answer = answer_question(
                question,
                chunks,
                int(choice["k"]),
                float(choice["threshold"])
            )

            if answer in [FALLBACK, REFUSAL]:
                outcome = answer
                st.error(answer)
            else:
                outcome = answer
                st.success(answer)

        st.session_state.history.append({
            "question": question,
            "outcome": outcome
        })

    st.sidebar.title("Conversation History")

    for item in st.session_state.history:
        st.sidebar.markdown(f"**Question:** {item['question']}")
        st.sidebar.markdown(f"**Outcome:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
