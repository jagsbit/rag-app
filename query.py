from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Settings you can tune
TOP_K = 4
MAX_DISTANCE = 1.2     # lower distance = more similar; chunks above this are dropped
SHOW_SCORES = False    # print distances while you're tuning

# Load the existing vector DB (must use the SAME embedding model as ingestion)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

# Prompt template with two placeholders
prompt = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}"""
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

question = input("Ask a question: ")

# a. Retrieve top-k chunks along with their distance scores
results = vectorstore.similarity_search_with_score(question, k=TOP_K)

if SHOW_SCORES:
    print("\nRetrieved chunks:")
    for doc, distance in results:
        page = doc.metadata.get("page_label", "?")
        preview = doc.page_content[:80].replace("\n", " ")
        print(f"  distance={distance:.3f} | page {page} | {preview}...")

# b. Keep only chunks that are close enough
retrieved_docs = [doc for doc, distance in results if distance < MAX_DISTANCE]

if len(retrieved_docs) == 0:
    print("\nNo relevant context found. Cannot answer the question.")
    exit()

# c. Join chunk texts into one context string
context = "\n\n".join(doc.page_content for doc in retrieved_docs)

# d. Fill the prompt and stream the LLM's answer
filled_prompt = prompt.invoke({"context": context, "question": question})

print("\nAnswer:")
for chunk in llm.stream(filled_prompt):
    print(chunk.content, end="", flush=True)
print()