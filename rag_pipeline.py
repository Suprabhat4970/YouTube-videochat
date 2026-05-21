import os
from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from google import genai


# =========================
# LOAD ENV VARIABLES
# =========================
load_dotenv()


class YouTubeRAG:
    def __init__(self):

        # Embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vectorstore = None

        # Gemini API Key
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "❌ GEMINI_API_KEY not found.\nCreate .env file and add:\nGEMINI_API_KEY=your_api_key"
            )

        # Gemini client
        self.client = genai.Client(api_key=api_key)

    # =========================================
    # LOAD TRANSCRIPT (ANY LANGUAGE)
    # =========================================
    def load_transcript(self, video_id):

        try:
            api = YouTubeTranscriptApi()

            # Get transcript list
            transcript_list = api.list(video_id)

            transcript = None

            # Try English first
            try:
                transcript = transcript_list.find_transcript(["en"])
            except:
                pass

            # If English unavailable → use Hindi/any available language
            if transcript is None:

                available = list(transcript_list)

                if len(available) == 0:
                    raise Exception("No transcript available")

                transcript = available[0]

            # Fetch transcript
            fetched = transcript.fetch()

            # Convert transcript to text
            formatter = TextFormatter()
            text = formatter.format_transcript(fetched)

            return text

        except Exception as e:
            raise Exception(
                f"""
❌ Failed to fetch transcript.

Possible reasons:
- Video has no subtitles
- Subtitles disabled
- Region blocked
- Invalid video ID

Original error:
{e}
"""
            )

    # =========================================
    # BUILD VECTOR DATABASE
    # =========================================
    def build_index(self, text):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        docs = splitter.create_documents([text])

        self.vectorstore = FAISS.from_documents(
            docs,
            self.embeddings
        )

    # =========================================
    # ASK QUESTIONS
    # =========================================
    def ask(self, question):

        docs = self.vectorstore.similarity_search(
            question,
            k=4
        )

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are a helpful AI assistant.

IMPORTANT RULES:
- Answer ONLY in English
- If transcript language is Hindi, translate to English
- Use ONLY the provided context
- Give short and clear answers
- Use bullet points when needed

CONTEXT:
{context}

QUESTION:
{question}
"""

        try:

            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt
            )

            return response.text

        except Exception as e:

            # Backup model
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash-lite",
                    contents=prompt
                )

                return response.text

            except Exception as e2:

                return f"""
❌ Gemini API Error

Main Error:
{e}

Backup Error:
{e2}

Try again after some time.
"""

    # =========================================
    # VIDEO SUMMARY
    # =========================================
    def summarize(self, text):

        prompt = f"""
Summarize this YouTube video transcript in English.

Rules:
- Use simple English
- Use bullet points
- Keep it short
- Translate Hindi to English if needed

TRANSCRIPT:
{text[:12000]}
"""

        try:

            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt
            )

            return response.text

        except Exception:

            response = self.client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=prompt
            )

            return response.text