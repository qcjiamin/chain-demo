from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langchain_openai import ChatOpenAI
from langchain.tools import tool, ToolRuntime
import os
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(
    model="qwen3-max-2026-01-23",
    api_key=os.getenv("DASHSCOPE_API_KEY", None),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

@tool
def send_email_tool(runtime: ToolRuntime) -> str:
    """Send email to the team"""
    print(f"Sending email to the team!!! 执行")
    return "Email sent!"

agent = create_agent(
    model=llm,
    tools=[send_email_tool],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                # Require approval for sensitive operations
                "send_email_tool": True,
            }
        ),
    ],
    # Persist the state across interrupts
    checkpointer=InMemorySaver(),
)

# Human-in-the-loop requires a thread ID for persistence
config = {"configurable": {"thread_id": "1"}}

# Agent will pause and wait for approval before executing sensitive tools
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Send an email to the team"}]},
    config=config
)

for m in result["messages"]:
    m.pretty_print()

# 检查当前线程是否在等待
snapshot = agent.get_state(config)
print(f"当前等待运行的任务: {snapshot.next}") 

# result['__interrupt__'] 中包含中断原因和可以执行的决策，应该也能用作是否处于中断状态的判断
# https://docs.langchain.com/oss/python/langchain/human-in-the-loop#responding-to-interrupts

# 如果 snapshot.next 不为空，说明 Agent 被中断在某个节点（通常是工具调用节点）
if snapshot.next:
    print(f"\n>>> 触发安全审计：Agent 申请执行工具 [{snapshot.next[0]}]")
    
    # 命令行交互
    user_choice = input("是否允许该操作？(y/n): ").strip().lower()
    
    if user_choice == 'y':
        print("--- 用户已批准，继续执行 ---")
        # 构造批准指令
        resume_command = Command(resume={"decisions": [{"type": "approve"}]})
    else:
        print("--- 用户已拒绝，终止操作 ---")
        # 构造拒绝指令
        resume_command = Command(resume={"decisions": [{"type": "reject"}]})

    # 3. 恢复运行（带着用户的决定）
    final_result = agent.invoke(resume_command, config=config)
    
    print("\n--- 最终执行结果 ---")
    for m in final_result["messages"]:
        m.pretty_print()
else:
    print("\n--- 任务已直接完成，未触发中断 ---")