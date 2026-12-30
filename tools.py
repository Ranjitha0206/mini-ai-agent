from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from dotenv import load_dotenv


load_dotenv()
llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite")

#Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

#Connect to existing ChromaDB
vector_store = Chroma(
    collection_name="langchain",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


@tool
def calculator(a:float, b:float, operation:str) -> str:
    """
    Perform basic mathematical Calculations.
    Suppotyed operations: add, subtract, multiply,divide
    """

    try:
        operation = operation.lower().strip()

        if operation == "add":
            result = a + b

        elif operation == "subtract":
            result = a - b

        elif operation == "multiply":
            result = a * b

        elif operation == "divide":
            if b == 0:
                return "Error: Division by zero is not allowed."
            result = a / b

        else:
            return "Invalid operation. Use add, subtract, multiply, or divide."

        return f"Result: {result}"

    except Exception as e:
        return f"Calculator error: {str(e)}"


#Create document Serach tool
@tool
def search_documents(query:str) -> str:
    """
    Search the project documentation and retrieve relevant information.
    Use this tool to answer questions about the project, its technologies,
    architecture, workflow, and database.
    """
    try:
        retrieved_docs = vector_store.similarity_search(query, k=3)

        if not retrieved_docs:
            return "No relevant information found in the documents."

        context = "\n\n".join(
            doc.page_content for doc in retrieved_docs
        )

        return context

    except Exception as e:
        return f"Document search error: {str(e)}"


#Create a list of available tools    
tools=[calculator, search_documents]

#Bind tools to Gemini
llm_with_tools = llm.bind_tools(tools)

#Test the calculator tool
if __name__=="__main__":
    '''
    result = calculator.invoke({"a":10, "b":5, "operation": "add"})

    print("Calculator result :", result)

    search_result = search_documents.invoke({"query": "What technologies does the project use?"})
    print("\n Document Search Result")
    print(search_result)
    '''


    #step 1: Ask gemini a quesion. Test Gemini tool selection
    question = "what technologies does the project use"
    response = llm_with_tools.invoke(question)
    
    #print("\n Gemini Tool Calls:")
    #print(response.tool_calls)

    if response.tool_calls:

        tool_messages = []


        for tool_call in response.tool_calls:

            #step 3: Identify the requested tool
            selected_tool = next(
                tool for tool in tools
                if tool.name == tool_call["name"]
            )

            #step 4: Execute the tool
            tool_result = selected_tool.invoke(tool_call["args"])

            #step 5:Create a proper tool reponse message
            tool_messages.append(
                ToolMessage(
                    content = str(tool_result),
                    tool_call_id = tool_call["id"]
                )
            )

        #step 6: Send the complete conversation to gemini

        messages = [
            HumanMessage(content=question),
            response,
            *tool_messages
        ]



        #step 5: Send the result back to Gemini
        final_response = llm.invoke(messages)

        print("\n Final Answer:", final_response.text)

    else:
        print("\n Final answer:", response.text)


