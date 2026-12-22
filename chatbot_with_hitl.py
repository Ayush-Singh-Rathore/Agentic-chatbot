from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import math
import requests
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import os 
from typing import Any
from langchain_core.tools import tool
from datetime import timedelta,timezone,datetime
from langgraph.types import interrupt, Command


import sqlite3
import requests
import math
import os




#Env loading
load_dotenv()

#Model Initialization
llm = ChatGroq(model="openai/gpt-oss-120b")

# Embeddings Model
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


def ingest_rag_document(file_path):
   DB_PATH = "faiss_db"
   loader = PyPDFLoader(file_path)
   docs = loader.load()

   splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
   chunks = splitter.split_documents(docs)
   vector_Store = FAISS.from_documents(chunks,embeddings)
   vector_Store.save_local(DB_PATH)


def get_retriever():
    DB_PATH = "faiss_db"
    vector_store = FAISS.load_local(
        folder_path= DB_PATH,
        embeddings = embeddings,
        allow_dangerous_deserialization= True
    )

    retriever = vector_store.as_retriever(
        search_type = "similarity",
        search_kwargs = {"k":4}
    )

    return retriever


@tool
def rag_tool(query: str) -> str:
    """
    Retrieve relevant information from the PDF document.

    Use this tool when the user asks factual or conceptual questions
    that may be answered using the stored PDF documents.

    Args:
        query: The question or search query used to retrieve PDF content.
    """
    retriever = get_retriever()
    documents = retriever.invoke(query)

    if not documents:
        return "No relevant information was found in the PDF."

    formatted_documents = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page", "Unknown page")

        formatted_documents.append(
            f"Document {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(formatted_documents)


#Tools

#Search Tool
search_tool = TavilySearch(
    max_results =2,
    topic="general",
    search_depth="advanced"
)

#Calculator tool
@tool
def calculator(expression: str) -> str:
    """
    useful from simple math calculations.
    Input should be a valid math expression.
    example: 2+2, math.sqrt(16), 10 * 5
    """

    try:
        allowed={
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        } 

        result = eval(expression, {"__builtins__": {}},allowed)
        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"


#Stock price tool
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch lastest stocke price for a given symbol (e.g. 'AAPL','TSLA')
    using Aplha Vantage with API key in the URL
        """

    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=UDILOFXMR7PJBCQE"
    response = requests.get(url)
    return response.json()

@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN_IN_THE_LOOP
    Before confirning the purchase, this tool will interrupt
    and wait for a humandecision (" )
    """

    decision = interrupt(f"Approve bying {quantity} shares of {symbol}? (yes/no) ?")

    if isinstance(decision,str) and decision.lower() == "yes":
        
      return {
         "status":"success",
         "message": f"Purchase order placed for {quantity} shares of {symbol}.",
         "symbol": symbol,
         "quantity": quantity,
      }
    else:
        return {
                 "status":"cancelled",
                 "message": f"Purchase order placed for {quantity} shares of {symbol} was declined by the bloody human.",
                 "symbol": symbol,
                 "quantity": quantity,
              }



    
# Weather tool
@tool
def get_weather(location: str) -> dict:
    """
    Fetch current weather information using OpenWeatherMap API.

    Args:
        location: City name (e.g. Delhi, Mumbai, London).

    Returns:
        Current weather details in dictionary format.
    """

    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return {"error": "OpenWeather API key is missing."}

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": location,
        "appid": api_key,
        "units": "metric"  # Celsius, meters/sec
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        data = response.json()

        # OpenWeather returns a 'cod' field for errors (e.g., 404 city not found, 401 invalid key)
        if response.status_code != 200:
            return {"error": data.get("message", "Weather API error")}

        main = data["main"]
        wind = data.get("wind", {})
        clouds = data.get("clouds", {})
        sys_info = data.get("sys", {})
        weather_list = data.get("weather", [])

        # Calculate local time using the timezone offset (in seconds)
        tz_offset = timedelta(seconds=data.get("timezone", 0))
        local_time = datetime.fromtimestamp(data["dt"], tz=timezone.utc) + tz_offset

        # Determine if it's day or night using sunrise/sunset timestamps
        sunrise = sys_info.get("sunrise", 0)
        sunset = sys_info.get("sunset", 0)
        is_day = "yes" if sunrise <= data["dt"] <= sunset else "no"

        return {
            "location": data.get("name"),
            "country": sys_info.get("country"),
            "local_time": local_time.strftime("%Y-%m-%d %H:%M"),
            "temperature": main.get("temp"),
            "feels_like": main.get("feels_like"),
            "humidity": main.get("humidity"),
            "wind_speed": wind.get("speed"),            # m/s in metric
            "wind_direction": wind.get("deg"),          # Meteorological degrees
            "pressure": main.get("pressure"),           # hPa
            "visibility": data.get("visibility"),       # Meters (max 10000)
            "cloud_cover": clouds.get("all"),           # Percentage
            "weather_description": [w.get("description") for w in weather_list],
            "is_day": is_day
        }

    except requests.RequestException as e:
        return {"error": str(e)}

# make tool list
tools= [get_stock_price, search_tool, calculator,get_weather, rag_tool,purchase_stock]

# Make the LLm tool-aware
llm_with_tools = llm.bind_tools(tools)


# State Defination
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]


# Node functions
def chat_node_function(state: ChatState):
    # Take the user query from the state

    """LLM node that can answer directly orcall an appropriate tool"""

    system_message = SystemMessage(content=(
        "You are a helpful Agentic Chatbot with access to several tools.\n\n"

            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `search_tool` for current events, recent information, or information "
            "that requires an internet search.\n"
            "- Use `calculator` for mathematical calculations. Do not calculate complex "
            "expressions manually when the calculator is available.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `get_weather` when the user asks about current weather for a location.\n\n"

            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
            "After receiving a tool result, provide a clear and helpful final answer."
    ))
    messages = [system_message,*state['messages']]

    response = llm_with_tools.invoke(messages)

    return {'messages':[response]}


#Node - 2 tool node
tool_node = ToolNode(tools)


#Setting checkpointer
conn = sqlite3.connect(database="chatbot.db",check_same_thread=False)
checkpoint = SqliteSaver(conn)

#Initializing the graph
graph = StateGraph(ChatState)

#add Node
graph.add_node('chat_node',chat_node_function)
graph.add_node('tools',tool_node)



# add edges
graph.add_edge(START,'chat_node')
#if llm asked for a tool , go to th ToolNode : else finish
graph.add_conditional_edges("chat_node",tools_condition)

graph.add_edge("tools","chat_node")

chatbot = graph.compile(checkpointer = checkpoint)


# Helper Function to get all threads present in the DB

def get_all_threads(): 
   all_threads = set()
   for ckpt in checkpoint.list(None):
       all_threads.add(ckpt.config['configurable']['thread_id'])

   return list(all_threads)