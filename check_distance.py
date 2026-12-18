from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

questions = [
    "What BLEU score did the big Transformer model get on WMT 2014 English-to-German?",
    "why do they divide by the square root of the key dimension?",
    "How many attention heads does the base model use, and which optimizer was used for training?",
    "What is positional encoding, how many layers does the encoder have, and what dropout rate was used?",
    "What optimizer was used for training, who won the 2018 FIFA World Cup, and what is the recipe for chocolate cake?",
    "What is the capital of India?",
    "Who is the president of the United States, and how tall is Mount Everest?",
    "How does the Transformer compare to BERT?"

]

for question in questions:
    results = vectorstore.similarity_search_with_score(question, k=3)
    print("\nQUESTION:", question)
    for doc, distance in results:
        preview = doc.page_content[:70].replace("\n", " ")
        print("  distance =", round(distance, 3), "|", preview)