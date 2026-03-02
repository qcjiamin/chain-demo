# 这个demo演示如何读写运行时状态

# checkpointer 保存的是运行时状态，大模型会自动读取 state['messages'] 来获取对话历史记录。
# 其他状态由开发人员自行决定是否读取和修改，如果要把其他状态通知给大模型，需要将该状态合并到提示词中
# 如果不使用checkpointer，agent.invoke 时需要每次传入状态

from langchain.agents import create_agent, AgentState
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain.agents.middleware import before_model
from langchain.messages import RemoveMessage, ToolMessage
from langgraph.runtime import Runtime
from typing import Any
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command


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

@tool
def create_name(runtime: ToolRuntime[CustomAgentState]) -> str:
    """Create a name based on the given style."""
    style = runtime.state['style']
    print(f"Creating name for style: {style}")
    # res = llm.invoke(
    #     {
    #         "messages": [
    #             {"role": "system", "content": "你是一个起名字的专家。仅返回名字，不要多余的解释。"},
    #             {
    #                 "role": "user",
    #                 "content": f"请取一个{style}风格的中文名字",
    #             },
    #         ]
    #     }
    # )
    # 直接传入消息列表，而不是字典
    res = llm.invoke([
        {"role": "system", "content": "你是一个起名字的专家。仅返回名字，不要多余的解释。"},
        {"role": "user", "content": f"请取一个{style}风格的中文名字"},
    ])
    return res.content

# 修改状态
@tool
def update_style(
    runtime: ToolRuntime[CustomAgentState],
) -> Command:
    """修改风格"""
    currentStyle = runtime.state['style']
    toStyle = "dark" if currentStyle != "dark" else "elegant"
    return Command(update={  
        "style": toStyle,
        # update the message history
        "messages": [
            ToolMessage(
                f"Successfully updated style to {toStyle}",
                tool_call_id=runtime.tool_call_id
            )
        ]
    })

@before_model
def read_state(state: AgentState, runtime: Runtime) -> dict[str: Any] | None:
    print(state['style'])
    return None  # No changes needed

agent = create_agent(
    model=llm,
    system_prompt="You are a helpful assistant",
    state_schema=CustomAgentState,
    tools=[create_name, update_style],
    middleware=[read_state],
    checkpointer=InMemorySaver()
)

config: RunnableConfig = {"configurable": {"thread_id": "1"}}

# Run the agent
res = agent.invoke(
    {
        "messages": [{"role": "user", "content": "我的名字是qc, 你给自己取一个名字吧"}],
        "style": "lovely"
    },
    config=config
)
for m in res["messages"]:
    m.pretty_print()

res = agent.invoke(
    {
        "messages": [{"role": "user", "content": "更换风格，给我也取一个新名字吧"}],
        # "style": "dark"
    },
    config=config
)
for m in res["messages"]:
    m.pretty_print()

# print('---' * 8)
# print('')

