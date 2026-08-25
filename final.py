"""
YouTube Video RAG Pipeline — Final Consolidated Version
=========================================================

Full pipeline: paste a YouTube URL/ID -> fetch transcript -> split -> embed ->
store (cached per video) -> retrieve -> answer questions about the video.

This is the "engine" for your YouTube chat app. In your Node/Express + React
app, you'd call these functions from a Python microservice (or via a
subprocess/FastAPI wrapper) whenever a user:
  1. Pastes a new video URL          -> index_video(video_id)
  2. Asks a question about a video   -> answer_question(video_id, question)

Everything here fixes the two bugs we hit earlier:
  - `except ClientError` never caught Gemini's real rate-limit error, because
    langchain_google_genai wraps it as `GoogleGenerativeAIError`. Fixed below.
  - No caching -> every question re-embedded the whole transcript. Fixed with
    `save_local` / `load_local` so each video is embedded only once.

Optional: set USE_OLLAMA=1 to run everything locally via Ollama instead of
Gemini (no API key, no rate limits, no cost) -- useful while developing so
you don't burn your Gemini quota testing repeatedly.
"""

import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# --------------------------------------------------------------------------
# Provider setup — Gemini by default, Ollama if USE_OLLAMA=1
# --------------------------------------------------------------------------
USE_OLLAMA = os.getenv("USE_OLLAMA", "0") == "1"

if USE_OLLAMA:
    from langchain_ollama import OllamaEmbeddings, ChatOllama

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    llm = ChatOllama(model="llama3.2", temperature=0.2)
    EMBED_RATE_LIMITED = False  # no rate limits locally
else:
    from google.genai.errors import ClientError
    from langchain_google_genai._common import GoogleGenerativeAIError
    from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.2,
    )
    EMBED_RATE_LIMITED = True

INDEX_DIR = Path("faiss_indexes")  # one subfolder per video_id
INDEX_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------------------
# Step 1a — Fetch transcript
# --------------------------------------------------------------------------
def extract_video_id(url_or_id: str) -> str:
    """Accepts a full YouTube URL or a bare video ID and returns the ID."""
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",  # watch?v=, /embed/, /v/
        r"^([0-9A-Za-z_-]{11})$",           # already just an ID
    ]
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract a video ID from: {url_or_id}")


def get_transcript(video_id: str) -> str:
    """Fetches the transcript for a video and returns it as one plain string."""
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=["en"])
        return " ".join(snippet.text for snippet in fetched)
    except TranscriptsDisabled:
        raise RuntimeError(f"Captions are disabled for video {video_id}.")
    except NoTranscriptFound:
        raise RuntimeError(f"No English transcript found for video {video_id}.")


# --------------------------------------------------------------------------
# Step 1b — Split
# --------------------------------------------------------------------------
def split_transcript(transcript: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=300)
    return splitter.create_documents([transcript])


# --------------------------------------------------------------------------
# Step 1c/1d — Embed + Store (with retry fix + per-video caching)
# --------------------------------------------------------------------------
def embed_with_retry(chunks, batch_size=50, max_retries=5):
    """Embeds chunks in batches with exponential backoff on rate limits.

    Fix applied: catches BOTH the raw SDK error (ClientError) and LangChain's
    wrapped error (GoogleGenerativeAIError), since langchain_google_genai
    re-raises ClientError as GoogleGenerativeAIError before it reaches here.
    """
    vector_store = None
    i = 0
    retries = 0

    catchable_errors = (ClientError, GoogleGenerativeAIError) if EMBED_RATE_LIMITED else ()

    while i < len(chunks):
        batch = chunks[i : i + batch_size]
        try:
            if vector_store is None:
                vector_store = FAISS.from_documents(batch, embeddings)
            else:
                vector_store.add_documents(batch)
            print(f"Embedded {i + len(batch)} / {len(chunks)}")
            i += batch_size
            retries = 0
        except catchable_errors as e:
            if "RESOURCE_EXHAUSTED" in str(e):
                if retries >= max_retries:
                    raise RuntimeError(
                        "Still rate-limited after multiple retries — this is "
                        "likely your daily/plan quota being exhausted, not a "
                        "transient rate limit. Check https://ai.dev/rate-limit "
                        "before retrying again."
                    ) from e
                wait = min(60, 5 * (2 ** retries))
                print(f"Rate limited, waiting {wait}s... (retry {retries + 1}/{max_retries})")
                time.sleep(wait)
                retries += 1
            else:
                raise
    return vector_store


def get_or_create_vector_store(video_id: str) -> FAISS:
    """Loads a cached FAISS index for this video if it exists, otherwise
    fetches the transcript, embeds it, and saves it for next time.

    This is the fix for the "2m41s every time" problem — a video is only
    ever embedded once.
    """
    index_path = INDEX_DIR / video_id

    if index_path.exists():
        print(f"Loading cached index for {video_id}...")
        return FAISS.load_local(
            str(index_path), embeddings, allow_dangerous_deserialization=True
        )

    print(f"No cached index for {video_id} — indexing now...")
    transcript = get_transcript(video_id)
    chunks = split_transcript(transcript)
    vector_store = embed_with_retry(chunks)
    vector_store.save_local(str(index_path))
    print(f"Saved index to {index_path}")
    return vector_store


def index_video(url_or_id: str) -> str:
    """Public entry point: index a video (or load it from cache). Returns
    the video_id, which the app should store/use as the key for chatting."""
    video_id = extract_video_id(url_or_id)
    get_or_create_vector_store(video_id)
    return video_id


# --------------------------------------------------------------------------
# Steps 2-4 — Retrieve, Augment, Generate (as one LCEL chain)
# --------------------------------------------------------------------------
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables=["context", "question"],
)

parser = StrOutputParser()


def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def build_chain(vector_store: FAISS):
    """Builds the retrieve -> augment -> generate chain for one video."""
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )

    return parallel_chain | prompt | llm | parser


def answer_question(url_or_id: str, question: str) -> str:
    """Public entry point: ask a question about a video. Uses the cached
    index if available, otherwise indexes the video first."""
    video_id = extract_video_id(url_or_id)
    vector_store = get_or_create_vector_store(video_id)
    chain = build_chain(vector_store)
    return chain.invoke(question)


# --------------------------------------------------------------------------
# Example usage / manual test
# --------------------------------------------------------------------------
if __name__ == "__main__":
    video = "https://www.youtube.com/watch?v=Gfr50f6ZBvo"  # paste any YouTube URL or ID

    print("Indexing video (first run will embed + cache; later runs load instantly)...")
    video_id = index_video(video)

    question = "Can you summarize the video?"
    print(f"\nQ: {question}")
    print("A:", answer_question(video_id, question))

    question = "Is nuclear fusion discussed in this video?"
    print(f"\nQ: {question}")
    print("A:", answer_question(video_id, question))
