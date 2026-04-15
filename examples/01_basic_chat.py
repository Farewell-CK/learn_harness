"""
示例 1：基础 LLM 调用

使用 OpenAI 兼容接口调用智谱 GLM-5-Turbo 模型。
这是最简单的调用方式，没有 Harness 的任何组件。
"""

from openai import OpenAI

# 初始化客户端（智谱兼容 OpenAI 接口）
client = OpenAI(
    api_key="your-api-key", base_url="https://open.bigmodel.cn/api/paas/v4/"
)

# 调用 LLM
response = client.chat.completions.create(
    model="glm-5-turbo",
    messages=[{"role": "user", "content": "你好，请介绍一下自己"}],
    max_tokens=1024,
    temperature=0.7,
)

# 输出回复
print(response.choices[0].message.content)
