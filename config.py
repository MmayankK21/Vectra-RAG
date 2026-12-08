"""Settings shared by ingest, answer and the web app. Values come from .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

KB_DIR = ROOT / "kb"
LOG_DIR = ROOT / "logs"

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://vectra:vectra@localhost:5433/vectra")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
EMBED_DIM = 1536  # dimension of text-embedding-3-small
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
