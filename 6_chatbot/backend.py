"""
LiveKit Voice Agent with LangGraph Integration (Latest API - 2025)
Uses the new Agent/AgentSession pattern
"""

from __future__ import annotations
import asyncio
import logging
from typing import Annotated
from dotenv import load_dotenv

load_dotenv()

# LangGraph / LangChain
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# LiveKit - Correct imports for latest API
from livekit import agents
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli, function_tool, RunContext
from livekit.plugins import silero, openai as lk_openai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================================
# 1. DEFINE TOOLS FOR LANGGRAPH
# ==========================================

@tool
def calculator(first_num: float, second_num: float, operation: str) -> str:
    """Perform basic arithmetic operations.
    
    Args:
        first_num: First number
        second_num: Second number
        operation: One of 'add', 'sub', 'mul', 'div'
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return "Error: Cannot divide by zero"
            result = first_num / second_num
        else:
            return f"Error: Unknown operation '{operation}'"
        
        return f"The result is {result}"
    except Exception as e:
        return f"Error in calculation: {str(e)}"

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city (mock data for demo).
    
    Args:
        city: Name of the city
    """
    # Mock weather data for demo
    weather_data = {
        "new york": "Sunny, 72°F",
        "london": "Cloudy, 15°C",
        "tokyo": "Rainy, 20°C",
        "paris": "Partly cloudy, 18°C",
        "delhi": "Hot and humid, 35°C",
        "other": "Weather data is currently unavailable. This is mock data for demo purposes Devpriya.",
    }
    
    city_lower = city.lower()
    if city_lower in weather_data:
        return f"The weather in {city} is {weather_data[city_lower]}"
    else:
        return f"Weather data for {city} is currently unavailable. This is mock data for demo purposes."

# ==========================================
# 2. SETUP LANGGRAPH
# ==========================================

class ChatState(dict):
    messages: Annotated[list[BaseMessage], add_messages]

def create_langgraph_agent():
    """Create a LangGraph agent with tools"""
    
    # Initialize LLM with tools
    llm_instance = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    tools = [calculator, get_weather]
    llm_with_tools = llm_instance.bind_tools(tools)
    
    # Define nodes
    def chat_node(state: ChatState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}
    
    tool_node = ToolNode(tools)
    
    # Build graph
    graph = StateGraph(ChatState)
    graph.add_node("chat", chat_node)
    graph.add_node("tools", tool_node)
    
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", tools_condition)
    graph.add_edge("tools", "chat")
    
    return graph.compile()

# ==========================================
# 3. LIVEKIT FUNCTION TOOLS (for LiveKit)
# ==========================================

@function_tool
async def lk_calculator(
    context: RunContext,
    first_num: float,
    second_num: float,
    operation: str
) -> str:
    """Perform arithmetic operations: add, sub, mul, div"""
    result = calculator.invoke({"first_num": first_num, "second_num": second_num, "operation": operation})
    return result

@function_tool
async def lk_weather(context: RunContext, city: str) -> str:
    """Get current weather for a city"""
    result = get_weather.invoke({"city": city})
    return result

# ==========================================
# 4. LIVEKIT VOICE AGENT
# ==========================================

async def entrypoint(ctx: JobContext):
    """Main entry point for the LiveKit agent"""
    
    logger.info("🎙️ Starting voice agent...")
    
    # Connect to room
    await ctx.connect()
    logger.info(f"✅ Connected to room: {ctx.room.name}")
    
    # Create agent with instructions and tools
    agent = Agent(
        instructions=(
            """
            You are an AI agent who helps people with calculations and weather information.
            """
        ),
        tools=[lk_calculator, lk_weather],
    )
    
    # Create agent session with voice components
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=lk_openai.STT(),
        llm=lk_openai.LLM(model="gpt-4o-mini"),
        tts=lk_openai.TTS(voice="alloy"),
    )
    
    # Start the session
    await session.start(agent=agent, room=ctx.room)
    
    # Send initial greeting
    await asyncio.sleep(1)
    await session.generate_reply(
        instructions="Greet the user warmly and let them know you can help with calculations and weather information."
    )
    
    logger.info("🚀 Voice assistant is ready!")

# ==========================================
# 5. RUN THE AGENT
# ==========================================

if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
        )
    )