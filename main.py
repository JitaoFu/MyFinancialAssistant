from my_financial_assistant.agent import primitive_agent
from my_financial_assistant.agent.simple_agent import SimpleAgent
from my_financial_assistant.agent.simple_react_agent import SimpleReActAgent
from my_financial_assistant.core.llm import LLMCore
from my_financial_assistant.agent.CharacterBuilder import CharacterBuilder

def agent_test():
    # 创建llm核心
    core = LLMCore()

    # 配置说话风格
    char = CharacterBuilder.default()

    # 创建agent
    test_agent = SimpleAgent(name="原型机", llm=core, character=char)

    # 运行
    test_agent.run("请帮我分析一下利通电子最近还能持有吗？感觉他的中报很强，但是现在股价不好")

def agent_test2_multiround():
    # 创建llm核心
    core = LLMCore()

    # 创建agent
    test_react_agent = SimpleReActAgent(name="ReAct原型机", llm=core)

    # 运行
    while(true):

        test_react_agent.run("帮我查询一下利通电子的股价")

if __name__ == '__main__':
    agent_test2()