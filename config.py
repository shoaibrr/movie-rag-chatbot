# config.py
import os
from dotenv import load_dotenv

load_dotenv()

# API Key (from .env file - NOT hardcoded!)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Model Settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"

# RAG Settings
TOP_K_RESULTS = 5
TEMPERATURE = 0.0
MAX_TOKENS = 300

# File Paths
CSV_PATH = "IMDB-Movie-Data.csv"