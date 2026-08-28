from my_financial_assistant.agent.simple_agent import SimpleAgent
from my_financial_assistant.agent.simple_react_agent import SimpleReActAgent
from my_financial_assistant.core.llm import LLMCore
from my_financial_assistant.agent.CharacterBuilder import CharacterBuilder
from my_financial_assistant.core.mcp_services.mcp_clients.search_client import create_search_client
import asyncio
def agent_test():
    # 创建llm核心
    core = LLMCore()

    # 配置说话风格
    char = CharacterBuilder.default()

    # 创建agent
    test_agent = SimpleAgent(name="原型机", llm=core, character=char)

    # 运行
    test_agent.run("请帮我分析一下利通电子最近还能持有吗？感觉他的中报很强，但是现在股价不好")

async def agent_test2_multiround():
    # 创建llm核心
    core = LLMCore()

    # 初始化时在外部传入client
    mcp_client = create_search_client()

    async with mcp_client:
        test_agent2 = SimpleReActAgent(name="ReAct原型机-002号", llm=core, mcp_client=mcp_client)
        print("🤖 Agent 已启动（输入 quit 可以退出）\n")
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 再见！")
                break

            if not user_input:
                continue
            if user_input.lower() == "quit":
                print("👋 再见！")
                break
            if user_input.lower() == "reset":
                test_agent2.reset()
                print("🔄 会话已重置\n")
                continue

            await test_agent2.run(user_input)


if __name__ == '__main__':
    asyncio.run(agent_test2_multiround())