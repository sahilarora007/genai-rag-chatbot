from dotenv import load_dotenv
from pathlib import Path
import streamlit as st
import time
import tempfile
import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ✅ Modern RAG imports (langchain-core only)
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ── Load environment ──────────────────────────────────────────────────────────
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Multi-Tone AI Assistant", page_icon="🤖")
st.title("🤖 Multi-Tone AI Chat Assistant")

# ── Sidebar ───────────────────────────────────────────────────────────────────
tone = st.sidebar.selectbox("Tone", ["Funny", "Serious", "Sarcastic", "Friendly"])
temperature = st.sidebar.slider("Creativity", 0.0, 2.0, 1.2)
uploaded_file = st.sidebar.file_uploader("Upload PDF", type=["pdf"])

# ── Prompts ───────────────────────────────────────────────────────────────────
def get_system_prompt(tone):
    return {
        "Funny": "You are witty and funny.",
        "Serious": "You are professional and precise.",
        "Sarcastic": "You are sarcastic but helpful.",
        "Friendly": "You are warm and friendly."
    }[tone]

# ── Model ─────────────────────────────────────────────────────────────────────
model = init_chat_model("groq:openai/gpt-oss-120b", temperature=temperature)

# ── Vector Store ──────────────────────────────────────────────────────────────
@st.cache_resource
def build_vectorstore(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        path = tmp.name

    docs = PyPDFLoader(path).load()
    os.unlink(path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, embeddings)

# ── Chat Memory (modern) ──────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = InMemoryChatMessageHistory()

# ── Display Chat ──────────────────────────────────────────────────────────────
for msg in st.session_state.chat_history.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# ── Streaming helper ──────────────────────────────────────────────────────────
def stream_text(text):
    placeholder = st.empty()
    out = ""
    for ch in text:
        out += ch
        placeholder.markdown(out)
        time.sleep(0.001)

# ── Chat Input ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Type your message...")

if user_input:

    st.session_state.chat_history.add_user_message(user_input)

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            if uploaded_file:
                vectorstore = build_vectorstore(uploaded_file.read())
                retriever = vectorstore.as_retriever()

                # ── Build RAG prompt ─────────────────────────────────────────
                history_text = "\n".join(
                    f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
                    for m in st.session_state.chat_history.messages
                )

                qa_prompt = ChatPromptTemplate.from_messages([
                    ("system",
                     get_system_prompt(tone) +
                     "\n\nUse the following context to answer:\n{context}" +
                     (f"\n\nChat history:\n{history_text}" if history_text else "")
                    ),
                    ("human", "{input}")
                ])

                # ── RAG chain (pure langchain-core + community) ───────────────
                def format_docs(docs):
                    return "\n\n".join(d.page_content for d in docs)

                rag_chain = (
                    {"context": retriever | format_docs, "input": RunnablePassthrough()}
                    | qa_prompt
                    | model
                    | StrOutputParser()
                )

                reply = rag_chain.invoke(user_input)

            else:
                # ── Normal Chat ────────────────────────────────────────────
                response = model.invoke(st.session_state.chat_history.messages)
                reply = response.content

            stream_text(reply)

    st.session_state.chat_history.add_ai_message(reply)