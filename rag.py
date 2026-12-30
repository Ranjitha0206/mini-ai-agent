from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import (GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI)


load_dotenv()

#step 1:Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

#step 2: Connect to the vector database Chroma
vector_store = Chroma(collection_name="langchain", embedding_function=embeddings, persist_directory="./chroma_db")



#step 3: Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite")

#step 4: Create resusable rag function
def ask_question(question):
    #Retrieve relevant chunks
    retreived_docs = vector_store.similarity_search(question, k=3)

    #combine retrieved content into context
    context = "\n\n".join(doc.page_content for doc in retreived_docs)       

    #Create prompt using retrieved context
    prompt = f"""
    Answer the question using only the information in the context below.

    If the answer is not available in the context, say that
    the information was not found in the documents.

    Context:
    {context}

    Question:
    {question}

    Answer:

    """

    #Generate answer using Gemini LLM
    response = llm.invoke(prompt)   
    return response.text

#step 5: Interactive loop to ask questions
while True: 
    user_question = input("\nEnter your question (or type 'exit' to quit): ")
    if user_question.lower() == 'exit':
        print("Exiting the program.")
        break

    answer = ask_question(user_question)
    print("\nAnswer:", answer)
