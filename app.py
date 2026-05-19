from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore

import streamlit as st
from time import sleep
import os

os.environ["USER_AGENT"] = "Mozilla/5.0"

st.subheader("Customer Support QnA Bot")


# SESSION STATE
if "web_loaded" not in st.session_state:
    st.session_state.web_loaded = False

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# PROCESS URLS
def process_urls(urls=[]):

    alldocs = []

    for url in urls:

        loader = WebBaseLoader(web_path=url)

        docs = loader.load()

        alldocs.extend(docs)

    # TEXT SPLITTING
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    splitter_docs = splitter.split_documents(alldocs)

    # EMBEDDINGS
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview"
    )

    # VECTOR STORE
    vector_db = InMemoryVectorStore.from_documents(
        documents=splitter_docs,
        embedding=embeddings
    )

    st.session_state.vector_db = vector_db
    st.session_state.web_loaded = True


# FIRST SCREEN → URL INPUT
if not st.session_state.web_loaded:

    urls = st.text_input(
        label="Enter Website URL",
        key="url_input"
    )

    if urls:

        with st.spinner("Loading website..."):

            process_urls(urls.split())

            st.success("Website loaded successfully!")

            sleep(1)

            st.rerun()


# SECOND SCREEN → CHATBOT
if st.session_state.web_loaded and st.session_state.vector_db:

    # DISPLAY OLD MESSAGES
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # CHAT INPUT
    query = st.chat_input(
        "Ask a question about the website...",
        key="chat_input"
    )

    if query:

        # USER MESSAGE
        st.session_state.messages.append(
            {
                "role": "user",
                "content": query
            }
        )

        with st.chat_message("user"):

            st.markdown(query)

        # SIMILARITY SEARCH
        records = st.session_state.vector_db.similarity_search(
            query=query,
            k=3
        )

        context = ""

        for chunk in records:

            context += chunk.page_content + "\n\n"

        # LLM
        llm = ChatGroq(
            model="llama-3.1-8b-instant"
        )

        prompt = f"""
        Answer the question based only on the provided context.

        Context:
        {context}

        Question:
        {query}
        """

        response = llm.invoke(prompt)

        answer = response.content

        # STORE AI MESSAGE
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        # DISPLAY AI MESSAGE
        with st.chat_message("assistant"):

            st.markdown(answer)