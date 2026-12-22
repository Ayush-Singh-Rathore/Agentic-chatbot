from dotenv import load_dotenv
load_dotenv()
from langgraph.graph import StateGraph,START,END
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated, Literal

from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage,BaseMessage
import operator
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

 
llm = ChatGroq(model="openai/gpt-oss-120b")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]

def chat_node_function(state: ChatState):
    # Take the user query from the state
    messages = state['messages']

    response = llm.invoke(messages)

    return {'messages':[response]}

conn = sqlite3.connect(database="chatbot.db",check_same_thread=False)
checkpoint = SqliteSaver(conn)

graph = StateGraph(ChatState)

#add Node

graph.add_node('chat_node',chat_node_function)



# add edges
graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

chatbot = graph.compile(checkpointer = checkpoint)


all_threads = set()
def get_all_threads(): 
   for ckpt in checkpoint.list(None):
       all_threads.add(ckpt.config['configurable']['thread_id'])

   return list(all_threads)