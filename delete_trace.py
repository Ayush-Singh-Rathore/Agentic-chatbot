from langsmith import Client
from dotenv import load_dotenv
import os

load_dotenv()

client = Client()
client.agents.delete("agentic-chatbot-project")