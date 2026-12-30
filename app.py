from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage

#load API key from .env file
load_dotenv()  # Load environment variables from .env file
api_key = os.getenv("GOOGLE_API_KEY")
print("API key loaded:", bool(api_key))  # Print whether the API key was loaded successfully

#Create the LLM
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key, temperature=0.7)

#Ask a question
#response = llm.invoke("What is the capital of France?");

#print the response
#print(response);
#print(response.content)  # Print the content of the response
#print(response.text)  # Print the text of the response
#for item in response.content:
    #if item["type"]=="text":
        #print(item["text"])
        

messages = []

while True:
    question = input("You: ")

    if question.lower() == "exit":
        break

    messages.append(HumanMessage(content=question))

    response = llm.invoke(messages)

    messages.append(AIMessage(content=response.content))

    print("AI:", response.text  )