import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from tools import calculator, search, resume_rag
from memory import get_memory

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

def main():
    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash", 
        google_api_key=api_key,
        temperature=0
    )
    
    tools = [calculator, search, resume_rag]
    memory = get_memory()
    agent_executor = create_react_agent(model, tools, checkpointer=memory)

    print("--- WELCOME ALIZA! SMART ASSISTANT IS READY ---")
    config = {"configurable": {"thread_id": "cli_thread"}}

    while True:
        user_input = input("\nALIZA: ").strip()
        if user_input.lower() == "quit": break
        if not user_input: continue

        print("\nAssistant: ", end="", flush=True)
        inputs = {"messages": [HumanMessage(content=user_input)]}
        
        try:
            for chunk in agent_executor.stream(inputs, config=config, stream_mode="values"):
                last_msg = chunk["messages"][-1]
                if last_msg.type == "ai" and last_msg.content:
                    # In a simple loop, this will print the final answer
                    final_text = last_msg.content
            print(final_text)
        except Exception as e:
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()