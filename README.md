# YouTube Video RAG Chat

Paste a YouTube video URL, and ask questions about what was actually said in it. Answers are generated **only** from the video's transcript — not from the model's general knowledge — using a Retrieval-Augmented Generation (RAG) pipeline built with LangChain.

Built while learning LangChain (Models → Prompts → Structured Output → Chains → Retrievers → RAG), as a first real project applying all of it together.

---

## How it works

```
YouTube URL
   │
   ▼
Extract video ID
   │
   ▼
Fetch transcript (youtube-transcript-api)
   │
   ▼
Split into chunks (RecursiveCharacterTextSplitter)
   │
   ▼
Embed chunks (Gemini embeddings, batched + rate-limit safe)
   │
   ▼
Store in FAISS  ──── cached to disk per video_id ────┐
   │                                                   │
   ▼                                                   │
 (user asks a question)                                │
   │                                                   │
   ▼                                                   │
Retrieve top-k relevant chunks  ◄─────────────────────┘
   │
   ▼
Fill prompt with retrieved context + question
   │
   ▼
Gemini LLM generates an answer grounded in the transcript
```

Every video is embedded **once** and cached to disk (`faiss_indexes/{video_id}/`) — asking a second question, or reopening the same video later, loads the cached index instead of re-embedding.

---

## Tech stack

| Piece | Tool |
|---|---|
| LLM (chat/answers) | Gemini (`gemini-2.5-flash`) via `langchain-google-genai` |
| Embeddings | Gemini (`gemini-embedding-001`) |
| Vector store | FAISS (local, file-based) |
| Transcript fetching | `youtube-transcript-api` |
| Chunking | `RecursiveCharacterTextSplitter` |
| Orchestration | LangChain Expression Language (LCEL) |
| Optional local mode | Ollama (`langchain-ollama`) — no API key, no rate limits |

---

## Setup

### 1. Install dependencies
```bash
pip install python-dotenv youtube-transcript-api langchain-community \
            langchain-google-genai faiss-cpu langchain-core
```

If you want to run locally via Ollama instead of Gemini (see below):
```bash
pip install langchain-ollama
```

### 2. Add your API key
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your_key_here
```
Get a free key at [aistudio.google.com](https://aistudio.google.com/apikey).

### 3. Run it
```bash
python youtube_rag_pipeline.py
```
This indexes a sample video and asks it two questions as a smoke test. Edit the `video` variable at the bottom of the script to point at any YouTube URL.

---

## Usage as a library

```python
from youtube_rag_pipeline import index_video, answer_question

# Index a video once (subsequent calls load the cache instantly)
video_id = index_video("https://www.youtube.com/watch?v=Gfr50f6ZBvo")

# Ask as many questions as you want
print(answer_question(video_id, "What is this video about?"))
print(answer_question(video_id, "What did they say about nuclear fusion?"))
```

- `index_video(url_or_id)` — extracts the video ID, fetches + chunks + embeds the transcript if not already cached, and returns the `video_id`.
- `answer_question(url_or_id, question)` — retrieves relevant chunks and returns a grounded answer as a plain string. Indexes the video automatically if it hasn't been indexed yet.

---

## Running fully locally (no API key, no rate limits)

Gemini's free tier has a fairly low embedding rate limit — indexing a video can hit `429 RESOURCE_EXHAUSTED` and take a couple of minutes with backoff retries. For development/testing, you can run everything locally instead via [Ollama](https://ollama.com):

```bash
# 1. Install Ollama: https://ollama.com/download
# 2. Pull the models used by this project
ollama pull llama3.2
ollama pull nomic-embed-text

# 3. Run the pipeline in local mode
USE_OLLAMA=1 python youtube_rag_pipeline.py
```
No code changes needed — the script switches its embedding/chat model based on the `USE_OLLAMA` environment variable. Answer quality is lower than Gemini, but there's no cost, no quota, and it works offline.

---

## Known limitations / next steps

- **No metadata on chunks** — retrieved chunks don't carry timestamps, so answers can't point back to *when* in the video something was said. Adding start-time metadata during splitting would enable "jump to this part of the video" links.
- **Single language** — transcript fetching is hardcoded to English (`languages=["en"]`). Videos without English captions will raise an error.
- **No conversational memory** — each question is answered independently; there's no chat history, so follow-up questions like "what did you mean by that?" won't have context from the previous answer.
- **Local script only** — this is a standalone Python module. To use it from a Node/Express + React app, it needs to be wrapped in a small API (e.g. FastAPI) that the backend calls over HTTP.
- **In-memory cache invalidation** — if a video's captions change or you want to force a re-index, delete its folder under `faiss_indexes/{video_id}/` manually.

---

## Project structure

```
.
├── youtube_rag_pipeline.py   # entire pipeline: fetch, split, embed, store, retrieve, chat
├── faiss_indexes/            # auto-created; one cached vector index per video_id
├── .env                      # GEMINI_API_KEY (not committed)
└── README.md
```
