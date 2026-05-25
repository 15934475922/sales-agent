# Logistics-Service-Agent-LangGraph: 智能跨境物流与配送客服Agent系统

本项目是一个基于 **LangGraph** 构建的、面向跨境物流与同城配送场景的闭环智能体（Agent）解决方案。它参考了开源社区中销售与服务类 Agent 的先进架构，将大模型（LLM）的自然语言交互能力与复杂的物流运单流转状态机深度结合。

本系统采用 **Python (LangGraph)** 作为 Agent 的核心编排层，通过标准的 RESTful API 与后端的 **Java / Spring Boot** 业务系统进行双向通信，利用 **Redis** 实现会话状态与短期记忆的持久化，利用 **MySQL 8.0** 存储结构化业务数据，并在管理端（**Vue3**）提供直观的 Agent 交互轨迹与异常运单人工审定面板，在用户端（**Uni-app / 微信小程序**）提供流畅的智能查件与寄件入口。

---

## 1. 系统架构与控制流

传统的 LLM 聊天机器人容易在复杂的长对话中迷失方向，而 LangGraph 通过**有向图（Directed Graph）**将业务逻辑固化为节点（Nodes）和边（Edges），确保 Agent 在规定的业务边界内运行。

```
                       +-----------------------+
                       | Uni-app 微信小程序前端 |
                       +-----------+-----------+
                                   | (WebSocket / HTTP)
                                   v
                       +-----------+-----------+
                       | Python LangGraph 服务 |
                       +-----------+-----------+
                                   |
           +-----------------------+-----------------------+
           |                       |                       |
           v                       v                       v
[ 大模型 (如 Claude/GPT) ]  [ Redis 会话与记忆流 ]   [ Spring Boot 业务网关 ]
                                                           |
                                               +-----------+-----------+
                                               |   MySQL 8.0 数据层     |
                                               +-----------------------+
```

### 核心状态图（State Graph）设计

```mermaid
graph TD
    START((开始)) --> Greeting[1. 欢迎与意图识别]
    Greeting --> Route{意图分流}
    
    Route -- 运费估算/查违禁品 --> Estimate[2. 寄件规划节点]
    Route -- 轨迹查询/拦截运单 --> WaybillMgmt[3. 运单流转节点]
    Route -- 清关异常/丢件理赔 --> AfterSales[4. 异常工单节点]
    
    Estimate --> CheckTools{是否需要调用API?}
    CheckTools -- 是 --> CallJavaAPI[5. 外部工具执行]
    CheckTools -- 否 --> Respond[6. 生成用户回复]
    
    WaybillMgmt --> HumanVerify{是否涉及理赔/拦截等敏感操作?}
    HumanVerify -- 是 --> HumanInTheLoop[7. 人工审核节点]
    HumanVerify -- 否 --> CallJavaAPI
    
    HumanInTheLoop -- 拒绝 --> Respond
    HumanInTheLoop -- 通过 --> CallJavaAPI
    
    CallJavaAPI --> UpdateState[更新图状态]
    UpdateState --> Respond
    Respond --> END((结束))
```

---

## 2. 图状态定义 (State)

在 LangGraph 中，整个图共享一个统一的状态对象。该状态对象在节点之间流转，并记录当前对话的所有上下文、已提取的槽位（Slots）以及待执行的工具。

```python
from typing import Annotated, List, Dict, Any
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    # 对话消息历史，自动追加
    messages: Annotated[List[BaseMessage], add_messages]
    
    # 用户基本信息槽位
    user_id: str
    current_waybill_id: str
    
    # 意图槽位提取 (如收发件国家、物品类型、重量)
    extracted_slots: Dict[str, Any]
    
    # 审批流状态: "pending", "approved", "rejected"
    approval_status: str
    
    # 当前挂起的工具调用信息
    pending_tool_call: Dict[str, Any]
```

---

## 3. 核心节点与逻辑实现 (Nodes & Routing)

### 3.1 意图路由节点 (Intent Routing)
利用 LLM 的 Structured Output 能力，识别用户当前诉求，并将其路由至对应的垂直子图。

```python
from langchain_core.pydantic_v1 import BaseModel, Field

class IntentSchema(BaseModel):
    intent: str = Field(description="用户意图分类: 'estimate' (运费/时效估算), 'waybill_control' (查件/修改拦截), 'claim' (理赔投诉), 'chitchat' (闲聊)")
    reason: str = Field(description="分类的依据和槽位提取")

def intent_router(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    
    # 调用大模型进行意图识别
    llm_with_structure = llm.with_structured_output(IntentSchema)
    response = llm_with_structure.invoke(messages)
    
    # 根据意图决定下一个前往的节点（条件边）
    if response.intent == "estimate":
        return "estimate_shipping"
    elif response.intent == "waybill_control":
        return "waybill_management"
    elif response.intent == "claim":
        return "after_sales_handler"
    else:
        return "general_chitchat"
```

### 3.2 运费估算与预审节点 (Estimate Shipping)
结合用户输入的物品名称、重量及目的地，调用业务系统接口进行合规性（禁限寄目录）判断并输出路线报价。

```python
import requests

def estimate_shipping_node(state: AgentState):
    slots = state.get("extracted_slots", {})
    item_name = slots.get("item_name")
    destination = slots.get("destination")
    
    # 1. 向上游 Spring Boot 系统请求禁限寄规则库和线路报价
    route_api_url = "http://springboot-backend/api/v1/logistics/routes/estimate"
    payload = {"itemName": item_name, "destination": destination, "weight": slots.get("weight")}
    api_data = requests.post(route_api_url, json=payload).json()
    
    # 2. 将API返回的合规结果与报价表交给 LLM 生成易读的回复
    prompt = f"针对寄往{destination}的{item_name}，系统判定: {api_data['complianceCheck']}。可选路线及报价为: {api_data['routes']}。请向用户做自然语言解答。"
    
    # 3. 大模型推理生成回复
    # ...
    
    return {"messages": [new_llm_message]}
```

---

## 4. 外部工具集成 (Tools)与 Spring Boot 桥接

### 4.1 查询轨迹状态工具 (Java API 桥接)
```python
from langchain_core.tools import tool

@tool
def check_waybill_status(waybill_id: str) -> str:
    """根据运单号查询跨境包裹的实时轨迹与清关状态（如：已揽收、清关中、派件中）。"""
    java_api_url = f"http://springboot-backend/api/v1/waybills/{waybill_id}/trace"
    try:
        response = requests.get(java_api_url, timeout=5)
        if response.status_code == 200:
            trace_desc = response.json().get("latestNode", "未知状态")
            return f"运单 {waybill_id} 当前最新轨迹为: {trace_desc}"
        return "未能获取到运单轨迹，请检查单号是否正确。"
    except Exception as e:
        return f"接口调用异常: {str(e)}"
```

### 4.2 敏感操作：包裹拦截与理赔审批 (带有人工审定的工具)
对于高风险操作（如包裹发往海外途中的拦截请求，或破损理赔），必须引入 **Human-in-the-loop** 机制。

```python
@tool
def request_package_intercept(waybill_id: str, reason: str) -> str:
    """针对在途包裹发起强制拦截退回请求。会产生额外费用，必须经过人工复核。"""
    # 此处不直接调用 Java 后端拦截，而是将状态挂起，等待 Vue3 管理端人工确认
    return f"已为您登记运单 {waybill_id} 的拦截诉求，原因: {reason}。正在等待物流专员审核确认可拦截节点..."
```

---

## 5. 人工介入流 (Human-in-the-loop)

当 Agent 判断用户触发拦截或理赔时，LangGraph 会在特定节点**中断（Interrupt）**，并将当前状态持久化到 Redis。Vue3 管理端的客服工作台会立刻收到工单提醒。

```python
from langgraph.checkpoint.redis import RedisSaver
from langgraph.graph import StateGraph, END

# 1. 初始化图
workflow = StateGraph(AgentState)

# 2. 添加节点与边
# ... (节点注册逻辑)

# 3. 配置 Redis 持久化检查点
redis_client = RedisSaver.from_conn_info(host="localhost", port=6337, db=0)

# 4. 编译图，并在进入敏感操作节点前设置中断
app = workflow.compile(
    checkpointer=redis_client,
    interrupt_before=["execute_sensitive_tool"]
)
```

### 恢复流控制流程
1. **中断触发**：Agent 运行到 `execute_sensitive_tool` 前暂停，保留当前的 `thread_id`。
2. **管理端介入**：Vue3 后台接收推送，物流客服核实海外仓状态后点击“同意拦截”或“驳回”。
3. **接口反馈**：Vue3 调用 Spring Boot，Spring Boot 向 Python 触发 `app.update_state`。
4. **继续运行**：Python 服务接收信号，Agent 沿着图的下一分支执行，完成系统拦截并告知用户。

---

## 6. 数据流与存储设计

### 6.1 Redis 键值设计
* **会话检查点**: `langgraph:checkpoint:{thread_id}` - 存储有向图的 Memory 和挂起的任务。
* **高频禁限寄目录**: `logistics:prohibited:rules` - 供 Agent 快速检索不同国家的违禁品清单，降低 MySQL 压力。

### 6.2 MySQL 8.0 表设计关联
在后端建立 Agent 客服审计表，便于异常追溯：

```sql
CREATE TABLE `t_agent_service_log` (
  `id` bigint NOT NULL AUTO_INCREMENT COMMENT '主键ID',
  `thread_id` varchar(64) NOT NULL COMMENT 'LangGraph会话ID',
  `user_id` bigint NOT NULL COMMENT '小程序用户ID',
  `waybill_id` varchar(64) DEFAULT NULL COMMENT '关联运单号',
  `last_intent` varchar(32) DEFAULT NULL COMMENT '最后识别意图',
  `interrupted` tinyint(1) DEFAULT '0' COMMENT '是否处于人工中断挂起状态',
  `create_time` datetime DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  `update_time` datetime DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (`id`),
  UNIQUE KEY `idx_thread` (`thread_id`),
  KEY `idx_waybill` (`waybill_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='物流Agent对话审计表';
```
