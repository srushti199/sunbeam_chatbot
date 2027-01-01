from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.embeddings import init_embeddings
import os
from dotenv import load_dotenv
import chromadb
import time

load_dotenv()

FILES = [
    './Data/pg_courses.json',
    './Data/internships.json',
    #'./Data/courses.json',
]

docs = []

for file in FILES:
    #Load the JSON file using JSONLoader
    loader = JSONLoader(file_path = file,jq_schema='.data[]',text_content=False)
    file_docs = loader.load()

    for doc in file_docs:
        doc.metadata["source"] = file

    docs.extend(file_docs)

print("Total documents:", len(docs))

#Chunk the documents into smaller pieces
splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50,separators = ["\n\n","\n","."," ",""])
chunks = splitter.split_documents(docs)
print("Total chunks:", len(chunks))   

#Embedding 
emb_model = init_embeddings(
    model="google_genai:gemini-embedding-2",
    api_key = os.getenv('GEMINI_API_KEY')
)

text = [chunk.page_content for chunk in chunks]
emb_vectors = []
batch_size = 5
for i in range(0,len(text),batch_size):
    batch = text[i:i+batch_size]
    vectors = emb_model.embed_documents(batch)
    emb_vectors.extend(vectors)
    print(f"Processed {len(emb_vectors)} / {len(text)}")
    if i+batch_size < len(text):
        time.sleep(65)

print(len(emb_vectors))


#store the embeddings into chromadb
VECDB_PATH = './knowledge_base'
VECDB_COLLECTION = 'courses'
db = chromadb.PersistentClient(VECDB_PATH)
collection = db.get_or_create_collection(VECDB_COLLECTION)
ids = [f"remaining_{i}" for i in range(len(chunks))]
metadata = [chunk.metadata for chunk in chunks]
collection.upsert(
    ids = ids,
    embeddings = emb_vectors,
    documents = text,
    metadatas = metadata,
)

print("Data stored successfully!")

# Check collection details
print("Total records in collection:", collection.count())