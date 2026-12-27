
from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy


load_dotenv()


client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)    


EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") 
KB_FOLDER = os.getenv("KB_FOLDER")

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


# add emdedding to the documents 
def add_embeddings(documents):
    for document in documents:
        vector = get_embeddings(document["text"])
        document["vector"] = vector  

    return documents
        


# to search the documents based on the query and return the most relevant document top k

def search_documents(query, documents, top_k=3):

    query_vector = get_embeddings(query)
    results = []
    for document in documents:
        score = cosine_similarity(query_vector, document["vector"])
        results.append({
            "source": document["source"],
            "text": document["text"],
            "size": len(document["text"]),
            "score": float(score)
        })  

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]



# testing method

def test(user_query, documents, top_k=3):
    print(f"User query: {user_query}")
    results = search_documents(user_query, documents, top_k)

    for r in results:
        print(f"{r['score']:.2f} - {r['size']} - {r['source']} characters")





# lest starting yrst
documents = load_documents()
documents = add_embeddings(documents)

print(f"we have embeded {len(documents)} docs")

user_query= "how many days i will get for maternity leave"

test(user_query, documents, 3)





