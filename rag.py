
from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy
import json

load_dotenv()


client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)    


EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") 
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

def get_embeddings(text):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def cosine_similarity(A, B):
    dot_product = numpy.dot(A, B)
    magnitude1 = numpy.linalg.norm(A)
    magnitude2 = numpy.linalg.norm(B)
    return dot_product / (magnitude1 * magnitude2)

# load the documentation files from the knowledge base folder
def load_documents(folder=KB_FOLDER):
    documents = []
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
                "source": filename,
                "text": f.read()
            })
    return documents


# add emdedding to the in chunks

def add_embeddings(chunks):
    for chunk in chunks:
        vector = get_embeddings(chunk["text"])
        chunk["vector"] = vector  

    return chunks
        



def chunk_document(document):
    chunksperfile = []

    chunk_id = 0

    for part in document["text"].split("\n\n"):
        part = part.strip()
        if part :
            chunksperfile.append({
                 "source" : document["source"],
                 "chunk_id" : chunk_id,
                 "text" : part
            })
            chunk_id += 1

    return chunksperfile

def create_chunks():

    documents = load_documents()
    chunks = []


    for document in documents:
        chunks.extend(chunk_document(document))

    return chunks


def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4);

def load_vector_store():
     with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
         return json.load(f)


# lest starting yrst
def load_chunks(): 

  if os.path.exists(VECTOR_STORE_FILE):

    chunks = load_vector_store()
    print(f"loaded {len(chunks)} chunks formt the vector store file")

  else:
    chunks = create_chunks()
    chunks = add_embeddings(chunks)
    save_vector_store(chunks)
    print(f"create and embeded chunks {len(chunks)} and saved into vectpr store file")

  return chunks

chunks = load_chunks()



def search(query, top_k=3):
    query_vector = get_embeddings(query)
    results = []
    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "source": chunk["source"],
            "text": chunk["text"],
            "chunk_id": chunk["chunk_id"],
            "size": len(chunk["text"]),
            "score": float(score)
        })  

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]









