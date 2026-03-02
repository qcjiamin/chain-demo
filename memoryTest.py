# checkpointer 保存的是运行时状态，大模型会自动读取 state['messages'] 来获取对话历史记录。
# 其他状态由开发人员自行决定是否读取和修改，如果要把其他状态通知给大模型，需要将该状态合并到提示词中

from langchain.agents import create_agent, AgentState
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain.agents.middleware import before_model
from langchain.messages import RemoveMessage
from langgraph.runtime import Runtime
from typing import Any
from langgraph.graph.message import REMOVE_ALL_MESSAGES


import os
from dotenv import load_dotenv
load_dotenv()

# AgentState 中默认包含message字段
class CustomAgentState(AgentState):  
    style: str

llm = ChatOpenAI(
    model="qwen3-max",
    api_key=os.getenv("DASHSCOPE_API_KEY", None),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

@before_model
def trim_message(state: AgentState, runtime: Runtime) -> dict[str: Any] | None:
    messages = state['messages']
    if len(messages) <= 2:
        return None # No changes needed
    first_message = messages[0]
    recent_messages = messages[-3:] if len(messages) % 2 == 0 else messages[-2:]
    new_messages = [first_message] + recent_messages

    return {"messages": [
        RemoveMessage(id=REMOVE_ALL_MESSAGES),
        *new_messages
    ]}

agent = create_agent(
    model=llm,
    system_prompt="You are a helpful assistant",
    state_schema=CustomAgentState,
    middleware=[trim_message],
    checkpointer=InMemorySaver()
)

config: RunnableConfig = {"configurable": {"thread_id": "1"}}

# Run the agent
res = agent.invoke(
    {
        "messages": [{"role": "user", "content": "我的名字是qc, 你给自己取一个简短的名字吧"}],
        "style": "lovely"
    },
    config=config
)
print('---' * 8)
print('')
for m in res["messages"]:
    m.pretty_print()

res = agent.invoke(
    {"messages": [{"role": "user", "content": "我的名字叫什么？你的名字叫什么？"}]},
    config=config
)

print('---' * 8)
print('')
for m in res["messages"]:
    m.pretty_print()

res = agent.invoke(
    {"messages": [{"role": "user", "content": "使用我的名字和你的名字造句，字数在20字以内"}]},
    config=config
)

print('---' * 8)
print('')
for m in res["messages"]:
    m.pretty_print()

res = agent.invoke(
    {"messages": [{"role": "user", "content": "跟我道别"}]},
    config=config
)
print('---' * 8)
print('')
for m in res["messages"]:
    m.pretty_print()
