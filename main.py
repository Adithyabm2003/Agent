import os
from typing import Annotated

import streamlit as st
from dotenv import load_dotenv
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch


# ---------------------------
# 0) Page config
# ---------------------------
st.set_page_config(page_title="LangGraph Agent ,For learing by Aditya B M", page_icon="🤖", layout="wide")


# ---------------------------
# 1) Environment & keys
# ---------------------------
load_dotenv()

def get_env_var(name: str) -> str:
    # Prefer Streamlit Cloud secrets when deployed, fallback to local env
    if "st.secrets" in globals() and name in st.secrets:
        return st.secrets[name]
    return os.getenv(name)

GOOGLE_API_KEY = get_env_var("GOOGLE_API_KEY")
TAVILY_API_KEY = get_env_var("TAVILY_API_KEY")

if not GOOGLE_API_KEY:
    st.error("Missing GOOGLE_API_KEY. Add it to .env or Streamlit Secrets.")
if not TAVILY_API_KEY:
    st.error("Missing TAVILY_API_KEY. Add it to .env or Streamlit Secrets.")


# ---------------------------
# 2) LangGraph State
# ---------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ---------------------------
# 3) Agent builder
# ---------------------------
@st.cache_resource(show_spinner=False)
def build_graph(model_name: str, tavily_results: int):
    """
    Create and compile the LangGraph graph with:
      - Gemini 2.5 Flash (tool-enabled)
      - Tavily search tool
      - Example 'multiply' tool
    """
    if not GOOGLE_API_KEY or not TAVILY_API_KEY:
        raise RuntimeError("API keys not set. Please set GOOGLE_API_KEY and TAVILY_API_KEY.")

    # LLM
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=GOOGLE_API_KEY,
    )

    # Tools
    tavily = TavilySearch(max_results=tavily_results)

    @tool
    def multiply(a: int, b: int) -> int:
        """Multiply two integers and return the product."""
        return a * b

    tools_list = [tavily, multiply]
    llm_with_tools = llm.bind_tools(tools_list)

    # Nodes
    def llm_node(state: State):
        ai_msg = llm_with_tools.invoke(state["messages"])
        return {"messages": [ai_msg]}

    tool_node = ToolNode(tools_list)

    # Graph
    builder = StateGraph(State)
    builder.add_node("llm", llm_node)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "llm")
    builder.add_conditional_edges("llm", tools_condition)
    builder.add_edge("tools", "llm")

    return builder.compile()


# ---------------------------
# 4) UI helpers
# ---------------------------
def ensure_session_state():
    if "graph" not in st.session_state:
        st.session_state.graph = None
    if "state" not in st.session_state:
        # Seed the conversation with a helpful system instruction
        st.session_state.state = {
            "messages": [
                ("system", "You are a helpful AI agent. "
                           "Use web search for any time-sensitive, factual, or 'latest' questions.")
            ]
        }
    if "show_traces" not in st.session_state:
        st.session_state.show_traces = False


def render_message(msg: BaseMessage | tuple):
    """Render a message (tuple or LangChain BaseMessage) in Streamlit."""
    if isinstance(msg, tuple):
        role, content = msg
        if role == "system":
            # Avoid cluttering UI; hide system by default
            with st.expander("System message", expanded=False):
                st.markdown(content)
            return
        with st.chat_message("user" if role == "user" else "assistant"):
            st.markdown(content)
        return

    # LangChain message objects
    role = msg.type  # 'human' | 'ai' | 'system' | 'tool'
    content = msg.content if getattr(msg, "content", None) else ""

    if role == "system":
        with st.expander("System message", expanded=False):
            st.markdown(content)
        return

    if role == "human":
        with st.chat_message("user"):
            st.markdown(content)
        return

    if role == "ai":
        with st.chat_message("assistant"):
            st.markdown(content or "...")
            # Show tool-calls if any
            if st.session_state.show_traces and isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                with st.expander("Tool calls", expanded=True):
                    for i, tc in enumerate(msg.tool_calls or []):
                        st.markdown(f"**Call {i+1}:** `{tc.get('name')}`")
                        st.code(tc.get("args", {}), language="json")
        return

    if role == "tool":
        # Tool results
        if st.session_state.show_traces:
            with st.expander("Tool result", expanded=True):
                st.markdown(content)
        return

    # Fallback
    with st.chat_message("assistant"):
        st.markdown(content)


# ---------------------------
# 5) Sidebar (config)
# ---------------------------
ensure_session_state()

with st.sidebar:
    st.header("⚙️ Settings")

    model_name = st.selectbox(
        "Model",
        ["gemini-2.5-flash"],
        index=0,
        help="Google Generative AI model for chat & tool-calling."
    )

    tavily_results = st.slider(
        "Tavily top results",
        min_value=1, max_value=5, value=2,
        help="Number of search results returned by Tavily."
    )

    st.session_state.show_traces = st.toggle("Show tool traces", value=False)

    # if st.button("🔄 Rebuild Agent"):
    #     st.session_state.graph = build_graph(model_name, tavily_results)
    #     st.toast("Agent rebuilt with new settings.", icon="✅")

    if st.button("🧹 Clear chat"):
        st.session_state.state = {
            "messages": [
                ("system", "You are a helpful AI agent. "
                           "Use web search for any time-sensitive, factual, or 'latest' questions.")
            ]
        }
        st.experimental_rerun()

# Lazy build on first load
if st.session_state.graph is None:
    try:
        st.session_state.graph = build_graph(model_name, tavily_results)
    except Exception as e:
        st.error(f"Failed to build agent: {e}")

# ---------------------------
# 6) Main UI
# ---------------------------
st.title("🤖 LangGraph Agent for learning by Adithya B M")
st.caption("Gemini 2.5 Flash + Tavily Search + Tools • Powered by LangGraph")

# Render chat history
for msg in st.session_state.state["messages"]:
    render_message(msg)

# Chat input
prompt = st.chat_input("Ask me anything…")
if prompt and st.session_state.graph is not None:
    # Append user message
    st.session_state.state["messages"].append(("user", prompt))
    render_message(("user", prompt))

    # Run one agent turn (LLM -> Tools -> LLM)
    with st.spinner("Thinking…"):
        try:
            new_state = st.session_state.graph.invoke(st.session_state.state)
            # Overwrite with the new state (includes AI/tool messages)
            st.session_state.state = new_state

            # Render the new messages that appeared after user's input.
            # (Simple approach: re-render all; or track length and render the tail.)
            # Here we re-render only the tail since we just appended the user message above.
            # Find the last user index and render subsequent.
            # Fallback: just render the final messages anew.
            # We'll simply render last 6 messages for brevity.
            tail = st.session_state.state["messages"][-6:]
            for m in tail:
                if isinstance(m, tuple) and m[0] == "user" and m[1] == prompt:
                    # We've already rendered the user's prompt live above.
                    continue
                render_message(m)

        except Exception as e:
            st.error(f"Agent error: {e}")
