"""
示例 4：工具注册中心

工具注册中心负责：
1. 定义工具：名称、描述、参数 schema
2. 注册工具：存储工具定义和执行函数
3. 生成 Schema：将工具定义转为 LLM 可理解的格式
4. 执行工具：根据 LLM 的调用请求执行对应函数
"""

import json
from typing import Callable, Dict, Any
from datetime import datetime


class ToolRegistry:
    """工具注册中心"""

    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, description: str, parameters: dict, func: Callable):
        """注册一个工具"""
        self.tools[name] = {
            "name": name,
            "description": description,
            "parameters": parameters,
            "function": func,
        }

    def get_tool_schema(self, name: str) -> dict:
        """获取工具的 JSON Schema（用于传给 LLM）"""
        tool = self.tools[name]
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }

    def get_all_schemas(self) -> list:
        """获取所有工具的 Schema"""
        return [self.get_tool_schema(name) for name in self.tools]

    def execute(self, name: str, arguments: dict) -> Any:
        """执行工具"""
        if name not in self.tools:
            raise ValueError(f"工具 {name} 未注册")
        return self.tools[name]["function"](**arguments)


# === 定义工具 ===


def get_current_time(timezone: str = "UTC") -> str:
    """获取当前时间"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"计算错误: {str(e)}"


def search_web(query: str) -> str:
    """搜索网络信息（模拟）"""
    return f"搜索结果：关于 '{query}' 的相关信息..."


# === 注册工具 ===
registry = ToolRegistry()

registry.register(
    name="get_current_time",
    description="获取当前日期和时间",
    parameters={
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "description": "时区，如 UTC, CST, PST",
                "default": "UTC",
            }
        },
        "required": [],
    },
    func=get_current_time,
)

registry.register(
    name="calculate",
    description="计算数学表达式",
    parameters={
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "要计算的表达式，如 2+3*4"}
        },
        "required": ["expression"],
    },
    func=calculate,
)

registry.register(
    name="search_web",
    description="搜索网络获取信息",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string", "description": "搜索关键词"}},
        "required": ["query"],
    },
    func=search_web,
)

# === 测试工具注册 ===
print("已注册工具:", list(registry.tools.keys()))

# 测试工具执行
print("\n=== 测试工具执行 ===")
print(f"get_current_time: {registry.execute('get_current_time', {})}")
print(f"calculate: {registry.execute('calculate', {'expression': '2+3*4'})}")
print(f"search_web: {registry.execute('search_web', {'query': 'Python 教程'})}")

# 查看工具 Schema
print("\n=== calculate 工具的 Schema ===")
print(json.dumps(registry.get_tool_schema("calculate"), indent=2, ensure_ascii=False))
