import streamlit as st

from utils.loader import get_article_text
from utils.chunker import split_text
from utils.embeddings import get_embeddings, model
from utils.retriever import VectorStore
from utils.llm import ask_llm


st.set_page_config(
    page_title="AI News Research Tool",
    page_icon="📰",
    layout="wide"
)

st.title("📰 AI-Powered News Research Tool")
st.write("Ask questions from multiple news articles.")


# ===========================
# URL INPUTS
# ===========================

st.sidebar.header("News Article URLs")

url1 = st.sidebar.text_input("Article URL 1")
url2 = st.sidebar.text_input("Article URL 2")
url3 = st.sidebar.text_input("Article URL 3")

process_button = st.sidebar.button("Process Articles")


# ==================================
# PROCESS ARTICLES
# ==================================

if process_button:

    urls = []

    if url1:
        urls.append(url1)

    if url2:
        urls.append(url2)

    if url3:
        urls.append(url3)

    if len(urls) == 0:
        st.sidebar.error("Please enter at least one URL.")

    else:

        with st.spinner("Processing articles..."):

            documents = []

            for url in urls:

                text = get_article_text(url)

                if text is None:
                    continue

                chunks = split_text(text)

                for chunk in chunks:

                    documents.append(
                        {
                            "text": chunk,
                            "source": url
                        }
                    )

            if len(documents) == 0:
                st.error("Could not load any articles.")

            else:

                chunk_texts = []

                for doc in documents:
                    chunk_texts.append(doc["text"])

                embeddings = get_embeddings(
                    chunk_texts
                )

                store = VectorStore()

                store.build(
                    embeddings,
                    documents
                )

                st.session_state.store = store
                st.session_state.documents = documents

                st.success(
                    f"Processed {len(urls)} articles successfully."
                )


# ==================================
# QUESTION INPUT
# ==================================

query = st.text_input(
    "Ask a Question"
)


# ==================================
# ANSWER BUTTON
# ==================================

if st.button("Get Answer"):

    if "store" not in st.session_state:
        st.error(
            "Please process articles first."
        )

    elif query == "":
        st.error(
            "Please enter a question."
        )

    else:

        with st.spinner("Searching..."):

            query_embedding = model.encode(
                query
            )

            results = st.session_state.store.search(
                query_embedding
            )

            context = "\n\n".join(
                [
                    r["text"]
                    for r in results
                ]
            )

            answer = ask_llm(
                query,
                context
            )

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Sources")

            sources = set()

            for r in results:
                sources.add(
                    r["source"]
                )

            for source in sources:
                st.write(source)