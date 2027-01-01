from langchain.embeddings import init_embeddings
import os
from dotenv import load_dotenv
import chromadb

load_dotenv()

VECDB_PATH = './knowledge_base'
VECDB_COLLECTION = 'courses'
db = chromadb.PersistentClient(VECDB_PATH)
collection = db.get_or_create_collection(VECDB_COLLECTION)

emb_model = init_embeddings(
    model="google_genai:gemini-embedding-2",
    api_key = os.getenv('GEMINI_API_KEY')
)

def retrive_data(question):
    que_emb = emb_model.embed_query(question)
    result = collection.query(query_embeddings=[que_emb],n_results=5)
    return result["documents"][0]