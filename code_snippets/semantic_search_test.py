
from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy




load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)    



def get_embeddings(text):
    response = client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL"),
        input=text
    )
    return response.data[0].embedding


def cosine_similarity(A, B):
    dot_product = numpy.dot(A, B)
    magnitude1 = numpy.linalg.norm(A)
    magnitude2 = numpy.linalg.norm(B)
    return dot_product / (magnitude1 * magnitude2)


text1 = "The quick brown fox jumps over the lazy dog."
text2 = "A fast, dark-colored fox leaps over a sleepy canine."  
text3 = "The sun is shining brightly in the clear blue sky."



embedding1 = get_embeddings(text1)
embedding2 = get_embeddings(text2)
embedding3 = get_embeddings(text3)

similarity1_2 = cosine_similarity(embedding1, embedding2)
similarity1_3 = cosine_similarity(embedding1, embedding3)   


print(f"Cosine similarity between text1 and text2: {similarity1_2:.4f}")
print(f"Cosine similarity between text1 and text3: {similarity1_3:.4f}")

