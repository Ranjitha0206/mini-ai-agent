from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv()

#Step 1: load the text document
loader = TextLoader("documents/project.txt", encoding = "utf-8")
documents = loader.load()

print("Documents loaded:", len(documents))


#step 2: split the documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)

chunks = text_splitter.split_documents(documents)
print("Chunks Created", len(chunks))

#step 3: Create embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

#Step 4: Store document chunks and their embeddings in a vector database Chroma

vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="./chroma_db")
print("Documents stored in ChromaDB successfully")
print("Documents indexing completed successfully")