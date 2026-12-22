from agentic_chatbot_backend import chatbot
from langchain_core.messages import BaseMessage, HumanMessage


config = {'configurable': {'thread_id': 'thread-id'}}

for message_chunk, metadata in chatbot.stream(
    {'messages':[HumanMessage(content="Generate a blog about Accenture")]},
    config = config,
    stream_mode = 'messages'):

    if message_chunk.content:
        print(message_chunk.content, end='',flush=True)



