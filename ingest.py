from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()  # reads the API key from .env

# 1. Load the PDF -> list of Document objects (one per page)
loader = PyPDFLoader("attention_all_you_need.pdf")
docs = loader.load()
print(f"Loaded {len(docs)} pages")

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

# print(type(chunks))
# print(type(chunks[0]))

# print(chunks[0].page_content)
# print(chunks[0].metadata)

# 3 + 4. Embed each chunk and store in the vector DB
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db",  # saves to disk
)
print("Ingestion done!")

