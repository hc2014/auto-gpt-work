# ReActAgent讲解



ReActAgent 是项目的核心控制器：它负责把“用户任务 → 大模型决策 → 工具执行 → 工具结果反馈 → 最终回答”串成一个循环。
代码位于 [Agent/ReAct.py](E:\\课程\\AI\\AutoGPT\\auto-gpt-work\\Agent\\ReAct.py)。
ReActAgent
 ├─ 初始化模型、工具、提示词和解析器
 ├─ 每一步询问 LLM 下一步该做什么
 ├─ 解析 LLM 返回的 Action JSON
 ├─ 调用对应工具
 ├─ 将工具结果加入短期记忆
 └─ 遇到 FINISH 时结束并返回答案

1. 初始化：__init__
   def __init__(self, llm, tools, work_dir, main_prompt_file,
   
             max_thought_steps=10):
   
   传入的关键参数：
   llm：语言模型，例如 gpt-4o
   tools：可用工具列表，例如 Excel 分析、文档问答、发邮件
   work_dir：默认数据目录 ./data
   main_prompt_file：Agent 的系统提示词文件
   max_thought_steps：最多循环次数；main.py 设置为 20
   初始化阶段做了四件事：
   self.output_parser = PydanticOutputParser(pydantic_object=Action)

self.robust_parser = OutputFixingParser.from_llm(
    parser=self.output_parser,
    llm=llm
)

self.__init_prompt_templates()
self.__init_chains()
Action 的结构定义在 [Agent/Action.py](E:\\课程\\AI\\AutoGPT\\auto-gpt-work\\Agent\\Action.py)：
class Action(BaseModel):
    name: str
    args: Optional[Dict[str, Any]]
例如模型应该生成：
{
  "name": "InspectExcel",
  "args": {
    "filename": "./data/2023年8月-9月销售记录.xlsx",
    "n": 3
  }
}
PydanticOutputParser 负责把 JSON 变成 Action 对象；OutputFixingParser 是容错层：如果模型 JSON 少引号、字段格式不正确等，它会让模型尝试修复后再解析。
2. 构造提示词：__init_prompt_templates
这个方法读取主提示词文件，并补全 Agent 每步决策需要的变量：
self.prompt = ChatPromptTemplate.from_messages([
    MessagesPlaceholder(variable_name="chat_history"),
    HumanMessagePromptTemplate.from_template(f.read()),
]).partial(
    work_dir=self.work_dir,
    tools=render_text_description(self.tools),
    tool_names=','.join([tool.name for tool in self.tools]),
    format_instructions=self.output_parser.get_format_instructions(),
)
其中：
chat_history：跨轮对话记忆；
tools：把工具的名字、参数和描述渲染成文本，放入提示词；
tool_names：可用工具名；
format_instructions：告诉模型 Action 的 JSON 格式；
agent_scratchpad：当前任务内已经发生的“行动—结果”记录，在实际执行时传入。
这里的 .partial(...) 类似“预先填写模板中的固定变量”。运行中只需再填 input、chat_history、agent_scratchpad。
3. 组合 LangChain 调用链：__init_chains
self.main_chain = self.prompt | self.llm | StrOutputParser()
含义很直接：
Prompt
  → LLM
  → 将模型回复转换成普通字符串
因为后面需要自行提取 JSON、执行工具，所以没有直接使用 LangChain 的内置 AgentExecutor。
4. 单步决策：__step
__step() 只负责“问模型下一步做什么”，不执行工具。
它将当前状态组织成：
inputs = {
    "input": task,
    "agent_scratchpad": "\n".join(short_term_memory),
    "chat_history": chat_history.messages,
}
然后流式调用模型：
for s in self.main_chain.stream(inputs, config=config):
    response += s
verbose=True 时会通过回调实时打印模型输出。
之后从回复中取出最后一段 JSON：
json_action = self.__extract_json_action(response)
action = self.robust_parser.parse(
    json_action if json_action else response
)
为什么取“最后一个” JSON 块？因为提示词曾要求模型先展示推理，再在结尾输出动作 JSON。这样做能忽略前面的文本，只解析最终指令。
若解析失败，代码不直接崩溃，而是构造一个 FINISH 动作，返回错误说明。
5. 查找并执行工具：__exec_action
def __exec_action(self, action: Action) -> str:
流程是：
Action.name
  → 在 self.tools 中匹配工具
  → tool.run(Action.args)
  → 返回执行结果字符串
工具查找依赖 __find_tool()：
for tool in self.tools:
    if tool.name == tool_name:
        return tool
如果模型编造工具名，则返回“找不到工具”的错误文本；如果参数不符合工具的 Pydantic 定义，会捕获 ValidationError；其他工具运行异常也会转为文本结果，交回给模型继续处理。
这很重要：工具出错不会立即让整个 Agent 退出，而是把错误作为 observation，让模型有机会调整参数或改用别的工具。
6. 核心循环：run
run() 才是完整 ReAct 流程。
short_term_memory = []
thought_step_count = 0

while thought_step_count < self.max_thought_steps:
每次循环：
① 调用 LLM 选择 Action
② 若是 FINISH，返回最终回答
③ 否则执行 Action 对应的工具
④ 把“模型决策 + Action + 工具结果”写入短期记忆
⑤ 进入下一轮
关键代码是：
action, response = self.__step(...)

if action.name == "FINISH":
    reply = self.__exec_action(action)
    break

observation = self.__exec_action(action)

short_term_memory.append(
    self.__format_thought_observation(
        response, action, observation
    )
)
short_term_memory 可以理解为当前问题的工作笔记。例如：
模型：需要先查看销售表结构
Action(name=InspectExcel, filename=...)
返回结果：列名为 日期、产品、供应商、销售额……
下一轮模型便会看到这些信息，知道列名和数据结构，因此能继续选择 AnalyseExcel 完成计算。
任务完成后，run() 会写入长期对话记忆：
chat_history.add_user_message(task)
chat_history.add_ai_message(reply)
短期记忆只存在于本次任务；聊天历史则保留到下一次用户提问。
7. 一个实际例子
用户输入：
9 月份的销售额是多少？
典型路径可能是：
第 0 步
  LLM → InspectExcel
  工具 → 返回列名和前三行数据

第 1 步
  LLM → AnalyseExcel
  工具 → 生成并执行 pandas 统计代码，返回 9 月总销售额

第 2 步
  LLM → FINISH
  工具 → 原样返回最终答案
8. 这个类的设计重点
自己维护循环，因此容易观察 ReAct 的原理；
通过短期记忆连接同一任务的多次工具调用；
通过聊天历史连接多轮用户对话；
有格式修复与工具异常捕获，避免单次模型输出不规范就崩溃；
通过 max_thought_steps 防止无限调用工具。
需要特别留意的风险是：AnalyseExcel 能执行模型生成的 Python，ReActAgent 本身没有权限控制或代码安全隔离；学习项目中可以接受，真实业务中必须限制可执行代码与可访问文件范围。
