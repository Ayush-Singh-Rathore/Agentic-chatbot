from langgraph.graph import StateGraph,START,END
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
import operator
from langchain_core.messages import SystemMessage, HumanMessage,BaseMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver

from datetime import datetime, timezone, timedelta

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool

import sqlite3
import requests
import math
import os

#Env loading
load_dotenv()

#Model Initialization
llm = ChatGroq(model="openai/gpt-oss-120b")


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
tools= [get_stock_price, search_tool, calculator,get_weather]

# Make the LLm tool-aware
llm_with_tools = llm.bind_tools(tools)


# State Defination
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]


# Node functions
def chat_node_function(state: ChatState):
    # Take the user query from the state
    messages = state['messages']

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
all_threads = set()
def get_all_threads(): 
   for ckpt in checkpoint.list(None):
       all_threads.add(ckpt.config['configurable']['thread_id'])

   return list(all_threads)