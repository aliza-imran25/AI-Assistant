import os
from dotenv import load_dotenv # type: ignore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent  # type: ignore

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

def main():
    model = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash", 
        google_api_key=api_key,
        temperature=0
    )
    
    tools = []

    agent_executor = create_react_agent(model, tools)

    print("--- WELCOME ALIZA! I AM YOUR AI ASSISTANT ---")
    print("Type 'QUIT' to exit.")

    while True:
        user_input = input("\nALIZA: ").strip()
        
        if user_input.lower() == "quit":
            break

        if not user_input:
            continue

        print("\nAssistant:", end=" ", flush=True)

        inputs = {"messages": [HumanMessage(content=user_input)]}
        
        try:
            for chunk in agent_executor.stream(inputs, stream_mode="updates"):
                if "agent" in chunk:
                    for message in chunk["agent"]["messages"]:
                        if hasattr(message, 'content') and message.content:
                            print(message.content, end="", flush=True)
            print() 
        except Exception as e:
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()