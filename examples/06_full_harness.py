"""
示例 6：完整的 Agent Harness

整合所有组件：
- 工具注册中心
- 规则引擎
- 可观测性（日志记录）
- 会话管理
"""

import json
from datetime import datetime
from typing import Callable, Dict, Any, List
from openai import OpenAI


# ==========================================
# 组件 1：工具注册中心
# ==========================================
class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, description: str, parameters: dict, func: Callable):
        self.tools[name] = {
            "name": name,
            "description": description,
            "parameters": parameters,
            "function": func,
        }

    def get_all_schemas(self) -> list:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in self.tools.values()
        ]

    def execute(self, name: str, arguments: dict) -> Any:
        return self.tools[name]["function"](**arguments)


# ==========================================
# 组件 2：规则引擎
# ==========================================
class RulesEngine:
    def __init__(self):
        self.input_rules = []
        self.output_rules = []
        self.tool_rules = []

    def add_input_rule(self, rule):
        self.input_rules.append(rule)

    def add_output_rule(self, rule):
        self.output_rules.append(rule)

    def add_tool_rule(self, rule):
        self.tool_rules.append(rule)

    def check_input(self, user_input: str) -> tuple:
        for rule in self.input_rules:
            ok, msg = rule(user_input)
            if not ok:
                return False, msg
        return True, ""

    def check_output(self, output: str) -> tuple:
        for rule in self.output_rules:
            ok, msg = rule(output)
            if not ok:
                return False, msg
        return True, ""

    def check_tool_call(self, tool_name: str, arguments: dict) -> tuple:
        for rule in self.tool_rules:
            ok, msg = rule(tool_name, arguments)
            if not ok:
                return False, msg
        return True, ""


# ==========================================
# 组件 3：可观测性（日志记录）
# ==========================================
class Logger:
    def __init__(self):
        self.logs: List[dict] = []

    def log(self, event_type: str, data: dict):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,
            "data": data,
        }
        self.logs.append(entry)
        print(f"[{event_type}] {json.dumps(data, ensure_ascii=False)[:100]}...")

    def get_trajectory(self) -> list:
        return self.logs


# ==========================================
# 组件 4：完整的 Agent Harness
# ==========================================
class AgentHarness:
    def __init__(
        self,
        api_key: str,
        system_prompt: str,
        registry: ToolRegistry,
        rules: RulesEngine,
        logger: Logger,
    ):
        self.client = OpenAI(
            api_key=api_key, base_url="https://open.bigmodel.cn/api/paas/v4/"
        )
        self.registry = registry
        self.rules = rules
        self.logger = logger
        self.messages = [{"role": "system", "content": system_prompt}]

    def chat(self, user_input: str, max_iterations: int = 5) -> str:
        self.logger.log("user_input", {"content": user_input})

        # 规则检查：输入
        ok, msg = self.rules.check_input(user_input)
        if not ok:
            self.logger.log("rule_violation", {"rule": "input", "message": msg})
            return f"输入被拒绝：{msg}"

        # 添加用户消息
        self.messages.append({"role": "user", "content": user_input})

        for i in range(max_iterations):
            self.logger.log(
                "llm_call", {"iteration": i + 1, "messages_count": len(self.messages)}
            )

            # 调用 LLM
            response = self.client.chat.completions.create(
                model="glm-5-turbo",
                messages=self.messages,
                tools=self.registry.get_all_schemas() if self.registry.tools else None,
                max_tokens=2048,
                temperature=0.7,
            )

            message = response.choices[0].message

            # 检查工具调用
            if message.tool_calls:
                self.messages.append(message)

                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    arguments = json.loads(tool_call.function.arguments)

                    # 规则检查：工具调用
                    ok, msg = self.rules.check_tool_call(tool_name, arguments)
                    if not ok:
                        self.logger.log(
                            "rule_violation", {"rule": "tool", "message": msg}
                        )
                        result = f"工具调用被拒绝：{msg}"
                    else:
                        # 执行工具
                        self.logger.log(
                            "tool_call", {"tool": tool_name, "args": arguments}
                        )
                        try:
                            result = self.registry.execute(tool_name, arguments)
                            self.logger.log(
                                "tool_result",
                                {"tool": tool_name, "result": str(result)[:100]},
                            )
                        except Exception as e:
                            result = f"工具执行错误: {str(e)}"
                            self.logger.log(
                                "tool_error", {"tool": tool_name, "error": str(e)}
                            )

                    # 添加工具结果
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": str(result),
                        }
                    )
            else:
                # 文本回复
                reply = message.content
                self.messages.append(message)

                # 规则检查：输出
                ok, msg = self.rules.check_output(reply)
                if not ok:
                    self.logger.log(
                        "rule_violation", {"rule": "output", "message": msg}
                    )
                    return "输出被规则拦截"

                self.logger.log("assistant_reply", {"content": reply[:100]})
                return reply

        return "达到最大迭代次数"


# ==========================================
# 使用示例
# ==========================================
if __name__ == "__main__":
    # 1. 定义工具
    def get_current_time(timezone: str = "UTC") -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def calculate(expression: str) -> str:
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return str(result)
        except Exception as e:
            return f"计算错误: {str(e)}"

    def read_file(path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()[:500]
        except Exception as e:
            return f"读取错误: {str(e)}"

    # 2. 注册工具
    registry = ToolRegistry()
    registry.register(
        "get_current_time",
        "获取当前时间",
        {
            "type": "object",
            "properties": {"timezone": {"type": "string", "description": "时区"}},
        },
        get_current_time,
    )

    registry.register(
        "calculate",
        "计算数学表达式",
        {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式"}
            },
            "required": ["expression"],
        },
        calculate,
    )

    registry.register(
        "read_file",
        "读取文件内容",
        {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "文件路径"}},
            "required": ["path"],
        },
        read_file,
    )

    # 3. 配置规则
    rules = RulesEngine()

    # 输入规则：禁止空输入
    rules.add_input_rule(
        lambda x: (False, "输入不能为空") if not x.strip() else (True, "")
    )

    # 输入规则：禁止危险命令
    rules.add_input_rule(
        lambda x: (False, "包含危险命令") if "删除所有文件" in x else (True, "")
    )

    # 工具规则：禁止读取敏感文件
    def check_read_file(tool_name, args):
        if tool_name == "read_file":
            path = args.get("path", "")
            if any(s in path for s in [".env", "password", "secret", "credential"]):
                return False, "禁止读取敏感文件"
        return True, ""

    rules.add_tool_rule(check_read_file)

    # 输出规则：禁止包含敏感信息
    rules.add_output_rule(
        lambda x: (False, "包含敏感信息") if "password" in x.lower() else (True, "")
    )

    # 4. 创建日志记录器
    logger = Logger()

    # 5. 创建 Harness
    harness = AgentHarness(
        api_key="your-api-key",
        system_prompt="你是一个有用的 AI 助手，可以帮助用户完成各种任务。",
        registry=registry,
        rules=rules,
        logger=logger,
    )

    # 6. 测试
    print("\n=== 测试 1：正常对话 ===")
    reply = harness.chat("你好！请帮我计算 25 * 48")
    print(f"回复: {reply}")

    print("\n=== 测试 2：规则拦截 ===")
    reply = harness.chat("")
    print(f"回复: {reply}")

    print("\n=== 测试 3：查看执行轨迹 ===")
    print(f"总日志数: {len(logger.logs)}")
    for log in logger.logs:
        print(f"  [{log['type']}] {log['timestamp']}")
