# Multi-Tone AI Chat Assistant

A production-ready conversational AI application built with **Streamlit** and **LangChain** that combines dynamic personality switching with **Retrieval-Augmented Generation (RAG)** — enabling both free-form conversation and context-aware PDF question answering, all in a single interface.

---

## 🚀 Features

- 🎭 **Four conversational tones** — Funny, Serious, Sarcastic, Friendly via dynamic system prompt switching
- 📄 **PDF-grounded Q&A** — Upload any document and ask questions; answers cite source pages
- 💬 **Persistent chat history** — Full multi-turn memory maintained across the session
- ⚡ **Real-time streaming** — Character-level response streaming for a natural chat experience
- 🎛️ **Adjustable creativity** — Temperature slider for controlling response randomness
- 📥 **Chat export** — Download full conversation history as a `.txt` file

---

## 🧠 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | Groq API (`gpt-oss-120b`) |
| LLM Orchestration | LangChain Core (LCEL) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector Store | FAISS |
| PDF Ingestion | PyPDFLoader + RecursiveCharacterTextSplitter |
| Environment | Python-dotenv |

---

## 🏗️ Architecture

The application operates in two modes depending on whether a PDF is uploaded:

**Standard Chat Mode**
User Input → System Prompt (Tone) → Chat History → LLM → Streamed Response

**RAG Mode (PDF Uploaded)**
User Input → FAISS Retriever (top-4 chunks) → Context + Chat History → LLM → Response + Source Pages

When a PDF is uploaded, the document is chunked into 500-token segments with 50-token overlap, embedded using HuggingFace sentence transformers, and indexed into a FAISS vector store. Queries are matched against the index semantically before being passed to the LLM as grounded context.

---

## 📂 Project Structure
genai-rag-chatbot/
├── chatmodels/
│   ├── UIchat.py        # Main Streamlit application
│   └── chat.py          # CLI-based chatbot (lightweight version)
├── embeddings/
│   └── embeddings.py    # HuggingFace embedding generation
├── .env                 # API keys (not committed)
├── requirements.txt
└── README.md

---

## ⚙️ Installation

```bash
git clone https://github.com/sahilarora007/genai-rag-chatbot.git
cd genai-rag-chatbot
pip install -r requirements.txt
```

**Environment Variables** — create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

---

## ▶️ Running the App

```bash
# Launch the Streamlit web UI
streamlit run chatmodels/UIchat.py

# Or run the lightweight CLI version
python chatmodels/chat.py
```

---

## 📸 Usage

1. Select a conversational tone from the sidebar
2. Adjust the creativity slider to control response variability
3. Optionally upload a PDF to activate RAG mode
4. Start chatting — in RAG mode, responses will include page-level source citations

---

## 🔮 Roadmap

- [ ] Multi-document RAG support
- [ ] Persistent vector database (ChromaDB / Pinecone)
- [ ] Voice input and text-to-speech output
- [ ] Model selector (switch between Groq, OpenAI, Gemini)
- [ ] Authentication and user session management

---

## 📜 License

MIT License — free to use, modify, and distribute.
