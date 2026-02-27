from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from dotenv import load_dotenv
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

# -------------------
# 1. LLM
# -------------------
llm = ChatOpenAI(model="gpt-5")

# -------------------
# 2. MCP Client
# -------------------

# client = MultiServerMCPClient(
#     {
#         "airthmatics":{
#             "transport":"stdio",
#             "command":"python3",
#             "args":["/home/shivani/mcp/math-server/main.py"]
#         }
#     }
# )

# HW: Add more servers after serching on internet - `What are some intresting and useful mcp servers?`
client = MultiServerMCPClient(
    {
        "airthmatics": {
            "transport": "stdio",
            "command": "fastmcp",
            "args": ["run", "/home/shivani/mcp/math-server/main.py", "--no-banner", "--transport", "stdio"]
        },
        "expense": {
            "transport": "streamable_http",
            "url": "https://junior-amaranth-herring.fastmcp.app/mcp"
        },
    }
)
# uv run fastmcp run main.py --no-banner --transport stdio

# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# 4. Graph
# -------------------
async def build_graph():

    tools = await client.get_tools()
    # print(tools)
    llm_with_tools = llm.bind_tools(tools)
    
    # -------------------
    # 4. Nodes
    # -------------------
    async def chat_node(state: ChatState):
        """LLM node that may answer or request a tool call."""
        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    # -------------------
    # 5. Checkpointer
    # -------------------

    # -------------------
    # 6. Graph
    # -------------------
    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges("chat_node",tools_condition)
    graph.add_edge('tools', 'chat_node')

    chatbot = graph.compile()
    return chatbot

async def main():
    chatbot = await build_graph()

    # -------------------
    # 8. Invoke
    # -------------------
    # tool1_prompt = "Find the modulous of 132354 and 23 and give answer like a cricket commentator."
    # tool1_prompt = "Add an of 200INR for a udemy course for today."
    tool1_prompt = "Provide me all the expence from 1st to 31st November"
    response = await chatbot.ainvoke({'messages': [HumanMessage(content=tool1_prompt)]})
    print(response['messages'][-1].content)


if __name__ == "__main__":
    asyncio.run(main())