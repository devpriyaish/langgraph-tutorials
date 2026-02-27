import sqlite3

from dotenv import load_dotenv

from typing import TypedDict, Annotated

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

llm = ChatOpenAI()

class ChatState(TypedDict):
  messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState) -> dict:
  messages = state['messages']
  response = llm.invoke(messages)
  return {'messages': [response]}

conn = sqlite3.connect('langgraph.db', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

# response = chatbot.invoke({'messages': [HumanMessage(content="What is my name?")]}, config={"configurable": {"thread_id": "thread-1"}})
# print(response)

def retrive_all_threads():
  all_threads = set()
  for checkpoint in checkpointer.list(None):
    all_threads.add(checkpoint.config['configurable']['thread_id'])

  return list(all_threads)