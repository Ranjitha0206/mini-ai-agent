import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_google_genai import (ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings)
from langgraph.graph import StateGraph, START, END
from langchain_chroma import Chroma
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages

from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError(
        "GOOGLE_API_KEY is missing. Please check your .env file"
    )

from tools import llm_with_tools,tools

#step 1: Define agent state
class AgentState(TypedDict):
    question: str
    context: str
    answer: str
    route: str
    messages: Annotated[list[AnyMessage], add_messages]

#step 2: Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite")

#step 3: Connect to existing ChromaDB
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

if not os.path.isdir("./chroma_db"):
    raise FileNotFoundError(
        "ChromaDB database not found. "
        "Please run index_documents.py first."
    )

vector_store = Chroma(
    collection_name="langchain",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


#step 4: Create routing mode
def router(state: AgentState):
    question = state["question"].lower()

    calculate_keywords = [
        "calculate", "multiply", "add", "divide", "subtract",
        "addition", "plus", "minus", "times",
        "multiplied", "divided", "added"
    ]

    if any(keyword in question for keyword in calculate_keywords):
        return {"route" : "tool"}
    
    project_keywords = [
        "project", "technology", "database",
        "langchain", "chroma", "workflow", 
        "agent", "llm", "embedding", "vector store", 
        "langgraph","rag"
    ]

        # Check whether this is a project-related follow-up question
    history = state["messages"][:-1]

    history_text = " ".join(
        str(message.content) for message in history
    ).lower()

    follow_up_phrases = [
        "which one",
        "what is its",
        "what's its",
        "its purpose",
        "what does it",
        "how does it",
        "why is it",
        "what about it"
    ]

    if (
        any(phrase in question for phrase in follow_up_phrases)
        and any(keyword in history_text for keyword in project_keywords)
    ):
        return {"route": "rag"}

    # Check current question
    if any(keyword in question for keyword in project_keywords):
        return {"route": "rag"}

    '''
    # Check previous conversation
    if len(state["messages"]) > 1:
        return {"route": "rag"}
    return {"route" : "general"}
    '''
    # Default route for general and personal questions
    return {"route": "general"}

#step 5: decide the next node
def route_question(state: AgentState):
    if state["route"] == "rag":
        return "retrieve"

    elif state["route"] == "tool":
        return "tool_chatbot"

    return "general"


#step 6: create Retrieval node
def retrieve_documents(state: AgentState):
    # Get previous conversation messages
    history = state["messages"][:-1]

    # Rewrite follow-up question into a standalone search query
    if history:
        prompt = [
            SystemMessage(
                content="""
                Rewrite the latest user question into a standalone
                question suitable for searching project documents.

                Use the conversation history to understand references
                such as 'it', 'its', and 'which one'.

                Return only the rewritten question.
                Do not answer the question.
                """
            )
        ] + history + [
            HumanMessage(content=state["question"])
        ]

        response = llm.invoke(prompt)
        search_query = response.text.strip()

    else:
        search_query = state["question"]

    print("Search query:", search_query)

    # Search ChromaDB using the rewritten question
    retrieved_docs = vector_store.similarity_search(search_query, k=3)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    print("\nRetrieved document chunks:")

    for doc in retrieved_docs:
        print("--------------------")
        print(doc.page_content)

    return {"context": context}


#step 7: Create a RAG answer node
def rag_answer(state: AgentState):
    
    if not state["context"].strip():
        answer = "The answer was not found in the documents."

        return {
            "answer": answer,
            "messages": [AIMessage(content=answer)]
        }
    
    prompt = f"""
             Answer the question using only the context below.

    If the answer is not available in the context,
    say that it was not found in the documents.

    Context:
    {state["context"]}

    Question:
    {state["question"]}
    """

    conversation = [
        SystemMessage(content=prompt)
    ] + state["messages"]

    response = llm.invoke(conversation)

    return {
        "answer": response.text,
        "messages": [AIMessage(content=response.text)]
    }

#step 8: Create a general chatbot node
def general_chatbot(state: AgentState):
    conversation = [
        SystemMessage(
            content ="You are a helpful assistant. Use the conversation history "
                    "to answer follow-up questions. Remember information the "
                    "user shares during this conversation."
        )
    ] + state["messages"]

    #response = llm.invoke(state["question"])
    response = llm.invoke(conversation)
    return {
        "answer": response.text, 
        "route" : "general",
        "messages" : [AIMessage(content=response.text)]
    }

#step 12:Create tool-calling chatbot
'''
What does this do?
1. Takes the conversation history from AgentState.
2. Sends it to Gemini along with the available tools.
3. Gemini decides whether to call calculator, search_documents, or respond directly.
4. Returns Gemini's response to the LangGraph state.
'''

def tool_chatbot(state: AgentState):
    response = llm_with_tools.invoke(state["messages"])
    return {
        "messages" : [response],
        "answer": response.text
    }

#step 13: Create tool execution node
tool_node = ToolNode(tools)

"""
#Calling llm directly here: old step 3:Create a chatbot node
def chatbot(state: AgentState):
    response = llm.invoke(state["question"])
    return {"answer": response.text}
"""

#step 9: Cretate the graph
graph_builder = StateGraph(AgentState)

graph_builder.add_node("router", router)
graph_builder.add_node("retrieve", retrieve_documents)
graph_builder.add_node("rag_answer", rag_answer)
graph_builder.add_node("general", general_chatbot)

graph_builder.add_node("tool_chatbot", tool_chatbot)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "router")

graph_builder.add_conditional_edges(
    "router",
    route_question,
    {
        "retrieve": "retrieve",
        "tool_chatbot" : "tool_chatbot",
        "general": "general"
    }
)

# Tool-calling workflow
graph_builder.add_conditional_edges(
    "tool_chatbot",
    tools_condition
)

graph_builder.add_edge("tools", "tool_chatbot")

graph_builder.add_edge("retrieve", "rag_answer")
graph_builder.add_edge("rag_answer", END)
graph_builder.add_edge("general", END)


#step 10: Add conversation memory
memory = MemorySaver()

#step 10: Compile the graph with memory
agent = graph_builder.compile(checkpointer=memory)

#step 11: Run the agent with conversation memory
config = {
        "configurable": {
            "thread_id": "user-1"
        }
    }


while True:
    question = input("\n Ask a question (exit to quit): ")

    if question.lower() in ["exit", "quit"]:
        print("bye")
        break

    if not question.strip():
        print("Please enter a question")
        continue

    try:
        #raise Exception("Simulated API connection error")
        result = agent.invoke({
            "question": question, 
            "context": "", 
            "answer": "", 
            "route": "",
            "messages": [HumanMessage(content=question)]
            }, config=config)

        print("Selected route", result["route"])


        print("Answer", result["answer"])

    except Exception as e:
            print("An error occurred while processing your question.")
            print("Error details:", str(e))

