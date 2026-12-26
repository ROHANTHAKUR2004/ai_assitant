
from openai import OpenAI
from dotenv import load_dotenv
import os


load_dotenv()




client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)    



response = client.embeddings.create(
    model=os.getenv("EMBEDDING_MODEL"),
    input=["Hello, my dog is cute", "Hello, my cat is cute"]
)



for i, embedding in enumerate(response.data):
    print(f"Embedding for input {i}: {embedding.embedding[:10]}...")  # Print first 10 dimensions of the embedding