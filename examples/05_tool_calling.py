"""
示例 5：工具调用

这个示例展示了完整的工具调用流程：
1. 用户提问
2. LLM 判断需要调用工具
3. Harness 执行工具并获取结果
4. 将结果返回给 LLM
5. LLM 生成最终回复
"""

import json
from openai import OpenAI


class ToolCallingHarness:
    """支持工具调用的 Harness"""

    def __init__(self, api_key, registry, system_prompt=None):
        self.client = OpenAI(
            api_key=api_key, base_url="https://open.bigmodel.cn/api/paas/v4/"
        )
        self.registry = registry
        self.messages = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    def chat(self, user_input, max_iterations=3):
        # 添加用户输入
        self.messages.append({"role": "user", "content": user_input})

        for i in range(max_iterations):
            # 调用 LLM
            response = self.client.chat.completions.create(
                model="glm-5-turbo",
                messages=self.messages,
                tools=self.registry.get_all_schemas(),
                max_tokens=1024,
                temperature=0.7,
            )

            message = response.choices[0].message

            # 检查是否有工具调用
            if message.tool_calls:
                # 保存 AI 的工具调用请求
                self.messages.append(message)

                # 执行每个工具调用
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    arguments = json.loads(tool_call.function.arguments)

                    print(f"🔧 调用工具: {tool_name}")
                    print(f"   参数: {arguments}")

                    # 执行工具
                    result = self.registry.execute(tool_name, arguments)
                    print(f"   结果: {result}")

                    # 将工具结果添加回消息
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": str(result),
                        }
                    )
            else:
                # 没有工具调用，返回文本回复
                reply = message.content
                self.messages.append(message)
                return reply

        return "达到最大迭代次数"


# === 使用示例 ===
if __name__ == "__main__":
    # 先导入工具注册中心
    import sys

    sys.path.insert(0, ".")
    from examples._04_tool_registry import registry

    harness = ToolCallingHarness(
        api_key="your-api-key",
        registry=registry,
        system_prompt="你是一个有用的助手。当需要获取时间、计算或搜索时，请使用相应的工具。",
    )

    # 示例 1：需要调用计算工具
    print("\n=== 示例 1：数学计算 ===")
    reply = harness.chat("请帮我计算 123 * 456 + 789")
    print(f"AI: {reply}")

    # 示例 2：需要调用时间工具
    print("\n=== 示例 2：获取时间 ===")
    reply = harness.chat("现在几点了？")
    print(f"AI: {reply}")

    # 示例 3：多轮对话（带记忆）
    print("\n=== 示例 3：多轮对话 ===")
    reply = harness.chat("刚才计算的结果是多少来着？")
    print(f"AI: {reply}")
