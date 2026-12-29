# ShopMate 简历描述

## 简历项目经历

**ShopMate 电商智能客服 Agent｜个人项目**

独立实现电商智能客服工作台，覆盖多轮接待、商品规格查询、订单跟踪、售后规则问答和人工复核；内置 24 款模拟服装及配饰，记录颜色、尺码和各规格库存，知识证据不足时转人工核实。

- **Agent 与上下文记忆：** 使用 LangGraph 编排路由 Agent 和五个领域 Agent；配置 DeepSeek Flash 时，Agent 结合最近对话发起有界 ReAct 循环，自主选择 MCP/RAG 工具，再根据返回的订单、商品规格或规则组织答复，而不是由程序按意图直接套固定话术。
- **流程与意图分流：** 将九类细意图分配到闲聊、商品、订单、规则和人工跟进五个领域 Agent 节点；商品、订单、规则和人工 Agent 可通过 tool calling 请求各自工具。订单查询优先按用户提到的商品或订单号检索，只有没有线索时才查询最近订单；多笔匹配时请用户选择。订单号缺失时保存待补充状态，收到补充后恢复查询；较早消息压缩为上下文摘要。
- **MCP 工具接入：** 通过 LangChain MCP Adapter 连接本地 MCP Server，按领域提供商品/规格检索、按商品线索搜索订单、订单详情/最近订单查询、售后资格/模拟退款、政策检索和人工工单创建工具。商品目录覆盖 24 款服装及配饰，并维护颜色、尺码和 SKU 级库存。
- **模拟售后闭环：** 退款资格由订单状态、签收日期和规则共同判断；符合条件且用户明确申请时，调用 MCP 模拟退款工具持久化幂等记录。回复明确标注“演示结果”，不连接支付渠道、不改变真实资金；未知操作转人工。
- **商品证据兜底：** 商品问答以数据库规格记录为依据；无匹配时先追问商品名称，知识证据不足时转人工复核。
- **混合 RAG 与应用闭环：** 对知识条目按语义边界分块并保留重叠，使用 Ollama 本地 BGE-M3 生成向量写入 Milvus Lite；融合 BM25、字符 n-gram TF-IDF、MCP 政策检索和向量召回，以 RRF 合并后执行置信度门槛，并支持可选 BGE 二阶段重排。证据不足时拒答并建人工跟进；人工审核可将标准答案写回知识库。
- **可观测性：** 可选接入 Langfuse LangChain Callback，将 LangGraph 调用链与应用 trace ID 关联，便于排查意图路由和模型响应。

**技术栈：** Python、FastAPI、LangChain、LangGraph、MCP、DeepSeek Flash（可配置）、Ollama、BGE-M3、Milvus Lite、BM25、TF-IDF、RRF、FastEmbed BGE-Reranker（可选）、Langfuse（可选）、React、TypeScript、SQLAlchemy、Alembic、SQLite/PostgreSQL、Docker Compose。

## 面试时的实现边界

- 知识召回由 BGE-M3 + Milvus Lite、BM25 和字符 n-gram TF-IDF 组成并以 RRF 融合；FastEmbed BGE-Reranker 需单独下载模型并启用。没有声称经过 Recall@K 基准评估。
- DeepSeek Flash 是通过 OpenAI 兼容客户端的可选配置；本地无 API Key 时走确定性规则、检索和演示工具。本次验收使用本地演示模式，没有宣称验证外部模型调用。
- 订单查询使用 synthetic seed data；符合演示条件且用户明确申请后会写入持久化模拟退款记录，但不会调用真实商城、物流、支付或退款服务。
- 知识问答输出引用匹配到的知识条目；匹配置信度是查询词覆盖度与 RRF 排名形成的启发式分值，不是经过校准的概率。
- Docker Compose 提供 FastAPI、React/Nginx 与 PostgreSQL 的部署定义；本次实际启动验证使用 WSL Conda、SQLite 和 Vite/FastAPI 本地服务。当前没有登录/RBAC，适合本地或受保护的演示网络。
