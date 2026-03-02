from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver 
from langchain_openai import ChatOpenAI 
import os
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(
    model="qwen3-max-2026-01-23",
    api_key=os.getenv("DASHSCOPE_API_KEY", None),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

agent = create_agent(
    model=llm,
    # tools=[get_user_info],
    checkpointer=InMemorySaver(),  
)

res = agent.invoke(
    {"messages": [{"role": "user", "content": "Hi! My name is Bob."}]},
    {"configurable": {"thread_id": "1"}},  
)
print(res["messages"][-1].content)

res = agent.invoke(
    {"messages": [{"role": "user", "content": "What is my name?"}]},
    {"configurable": {"thread_id": "1"}},  
)
print(res["messages"][-1].content)