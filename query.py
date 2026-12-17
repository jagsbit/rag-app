from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Load the existing vector DB (must use the SAME embedding model as ingestion)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

# Retriever: embeds the query + does similarity search + returns top k chunks
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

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

# a. Retrieve top-k chunks
retrieved_docs = retriever.invoke(question)

# b. Join chunk texts into one context string
context = "\n\n".join(doc.page_content for doc in retrieved_docs)

# c. Fill the prompt and call the LLM
filled_prompt = prompt.invoke({"context": context, "question": question})
 

print("\nAnswer:")

for chunk in llm.stream(filled_prompt):
    print(chunk.content, end="", flush=True)
print()  # new line at the end