"""
示例 2：会话管理

这个示例展示了如何维护对话历史，让模型能够记住上下文。
使用 OpenAI 兼容接口调用智谱 GLM-5-Turbo 模型。
"""

from openai import OpenAI


class SimpleSession:
    """最简会话管理器"""

    def __init__(self, system_prompt=None):
        self.messages = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    def add_user_message(self, content):
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content):
        self.messages.append({"role": "assistant", "content": content})

    def get_messages(self):
        return self.messages


class MinimalHarness:
    """最小可用 Harness"""

    def __init__(self, api_key, system_prompt=None):
        self.client = OpenAI(
            api_key=api_key, base_url="https://open.bigmodel.cn/api/paas/v4/"
        )
        self.session = SimpleSession(system_prompt)

    def chat(self, user_input):
        # 1. 添加用户输入到会话
        self.session.add_user_message(user_input)

        # 2. 调用 LLM
        response = self.client.chat.completions.create(
            model="glm-5-turbo",
            messages=self.session.get_messages(),
            max_tokens=1024,
            temperature=0.7,
        )

        # 3. 获取回复并保存到会话
        reply = response.choices[0].message.content
        self.session.add_assistant_message(reply)

        return reply


# === 使用示例 ===
if __name__ == "__main__":
    harness = MinimalHarness(
        api_key="your-api-key", system_prompt="你是一个友好的助手，擅长解答各种问题。"
    )

    # 第一轮对话
    print("用户: 你好，我想学习 Python")
    reply1 = harness.chat("你好，我想学习 Python")
    print(f"AI: {reply1}\n")

    # 第二轮对话（模型会记住上下文）
    print("用户: 有什么好的学习建议吗？")
    reply2 = harness.chat("有什么好的学习建议吗？")
    print(f"AI: {reply2}\n")

    # 查看完整的会话历史
    print("=== 完整会话历史 ===")
    for msg in harness.session.get_messages():
        print(f"[{msg['role']}]: {msg['content'][:50]}...")
