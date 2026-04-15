"""
示例 3：系统提示词

系统提示词定义了 AI 的行为模式和回复风格。
好的系统提示词可以显著提升输出质量。
"""

from openai import OpenAI


class SimpleSession:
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
    def __init__(self, api_key, system_prompt=None):
        self.client = OpenAI(
            api_key=api_key, base_url="https://open.bigmodel.cn/api/paas/v4/"
        )
        self.session = SimpleSession(system_prompt)

    def chat(self, user_input):
        self.session.add_user_message(user_input)

        response = self.client.chat.completions.create(
            model="glm-5-turbo",
            messages=self.session.get_messages(),
            max_tokens=1024,
            temperature=0.7,
        )

        reply = response.choices[0].message.content
        self.session.add_assistant_message(reply)

        return reply


# === 不同的系统提示词示例 ===

# 示例 1：编程导师
print("=== 示例 1：编程导师 ===")
coding_tutor = MinimalHarness(
    api_key="your-api-key",
    system_prompt="""你是一个专业的编程导师，专门帮助初学者学习编程。
请遵循以下原则：
1. 用简单易懂的语言解释概念
2. 提供具体的代码示例
3. 鼓励用户动手实践
4. 指出常见的错误和陷阱""",
)

reply = coding_tutor.chat("什么是变量？")
print(f"AI: {reply}\n")

# 示例 2：营销专家
print("=== 示例 2：营销专家 ===")
marketing_expert = MinimalHarness(
    api_key="your-api-key",
    system_prompt="""你是一位经验丰富的营销专家，擅长：
1. 创作吸引人的广告文案
2. 制定营销策略
3. 分析目标受众
4. 设计品牌定位

请用专业但易懂的语言回答，给出具体的建议和示例。""",
)

reply = marketing_expert.chat("请为我的咖啡店写一句广告语")
print(f"AI: {reply}\n")

# 示例 3：代码审查员
print("=== 示例 3：代码审查员 ===")
code_reviewer = MinimalHarness(
    api_key="your-api-key",
    system_prompt="""你是一个严格的代码审查员。审查代码时请：
1. 指出潜在的错误和 bug
2. 提出性能优化建议
3. 检查代码可读性和规范性
4. 给出具体的改进代码示例""",
)

reply = code_reviewer.chat("请审查这段代码：for i in range(len(list)): print(list[i])")
print(f"AI: {reply}\n")
