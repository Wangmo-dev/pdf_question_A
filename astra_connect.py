# astra_connect.py
from astrapy.db import AstraDB
import os
from dotenv import load_dotenv

load_dotenv()

# Get from your .streamlit/secrets.toml or environment
TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")

# Initialize Astra DB
db = AstraDB(
    token=TOKEN,
    api_endpoint=API_ENDPOINT
)

print("Connected to Astra DB!")
print("Collections:", db.list_collection_names())