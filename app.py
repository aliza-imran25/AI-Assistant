import streamlit as st
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

from tools import calculator, search, resume_rag
from memory import get_memory

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

@st.cache_resource
def get_agent():
    # Ensure you use a valid model name supported by your API key
    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash", 
        google_api_key=api_key,
        temperature=0
    )

    tools = [calculator, search, resume_rag]
    checkpointer = get_memory()

    agent = create_react_agent(
        model,
        tools,
        checkpointer=checkpointer # Use checkpointer for LangGraph
    )
    return agent

agent_executor = get_agent()

st.set_page_config(page_title="ASSISTANT AI", page_icon="🤖")
st.title("🤖 ASSISTANT (RAG + Tools + Memory)")

if "messages" not in st.session_state:
    st.session_state.messages = []

# For LangGraph memory, we need a consistent thread_id
THREAD_ID = "main_user_thread"

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask me about the resume or job...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        # Correct config for LangGraph state management
        config = {"configurable": {"thread_id": THREAD_ID}}
        inputs = {"messages": [HumanMessage(content=user_input)]}

        try:
            for chunk in agent_executor.stream(inputs, config=config, stream_mode="values"):
                # In 'values' mode, the last message in the list is the latest response
                if "messages" in chunk:
                    last_msg = chunk["messages"][-1]
                    if last_msg.type == "ai" and last_msg.content:
                        full_response = last_msg.content
                        response_placeholder.markdown(full_response)
        except Exception as e:
            full_response = f"Error: {e}"
            response_placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})