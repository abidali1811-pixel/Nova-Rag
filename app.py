import streamlit as st
from dotenv import load_dotenv

from main import ASSISTANT_NAME, assistant_names, get_pinecone_client


load_dotenv()
st.set_page_config(page_title="NovaTech Assistant", page_icon="💬")


@st.cache_resource
def get_client():
    return get_pinecone_client()


def verify_assistant(pc):
    names = assistant_names(pc)
    if ASSISTANT_NAME not in names:
        raise RuntimeError(
            f'Assistant "{ASSISTANT_NAME}" was not found. Run "py main.py setup" first.'
        )
    return True


st.title("NovaTech Support")
st.caption("Ask questions about NovaTech laptops and policies.")

with st.sidebar:
    st.subheader("Conversation")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

try:
    client = get_client()
    verify_assistant(client)
except Exception as error:
    st.error(f"Could not connect to Pinecone: {error}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.write(source)

question = st.chat_input("Ask NovaTech a question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Looking through NovaTech's documents..."):
            try:
                response = client.assistants.chat(
                    assistant_name=ASSISTANT_NAME,
                    messages=[
                        {"role": message["role"], "content": message["content"]}
                        for message in st.session_state.messages
                    ],
                )
                answer = response.message.content
                sources = []
                for citation in getattr(response, "citations", []) or []:
                    for reference in getattr(citation, "references", []) or []:
                        file_info = getattr(reference, "file", None)
                        file_name = getattr(file_info, "name", "Unknown document")
                        pages = getattr(reference, "pages", None)
                        page_info = f" — pages {pages}" if pages is not None else ""
                        source = f"{file_name}{page_info}"
                        if source not in sources:
                            sources.append(source)

                st.markdown(answer)
                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            st.write(source)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as error:
                st.error(f"Could not get a response from Pinecone: {error}")
