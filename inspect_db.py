from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

# 1. How many chunks are stored?
print("Total chunks:", vectorstore._collection.count())

# 2. Fetch the first 3 records, with everything included
data = vectorstore.get(limit=3, include=["documents", "metadatas", "embeddings"])

print("\nKeys in result:", data.keys())

for i in range(len(data["ids"])):
    print("\n" + "=" * 60)
    print("ID:       ", data["ids"][i])
    print("METADATA: ", data["metadatas"][i])
    print("TEXT:     ", data["documents"][i][:200], "...")
    emb = data["embeddings"][i]
    print("EMBEDDING: length =", len(emb), "| first 5 numbers =", list(emb[:5]))