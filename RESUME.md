# ShopMate 简历描述

## 简历项目经历

**ShopMate 电商智能客服 Agent｜个人项目**

独立实现电商智能客服工作台，覆盖多轮接待、订单查询、售后规则问答和人工复核；接入含 10 款服装、价格与库存的模拟商品目录，知识或商品证据不足时转人工核实。

- **Agent 与上下文记忆：** 使用 LangGraph 编排意图识别和业务工具；配置 DeepSeek Flash 时将最近对话交给 LLM 判断追问意图，再通过订单查询读取本轮提及的订单或演示账号最近订单，减少重复索要订单号。
- **流程与意图分流：** 将问候、商品、订单查询/售后、店铺规则及人工跟进等九类细意图收敛到五条工作流出口；规则和状态机由 Workflow 控制，LLM 负责意图理解和有依据的答复。订单号缺失时保存待补充状态，收到补充后恢复查询；近期对话保留原文，较早消息压缩为上下文摘要。
- **商品工具与证据兜底：** 建立包含 10 款服装、货号、价格和库存的模拟商品目录；商品问答以数据库记录为依据。知识检索无命中或目录无匹配时不猜测，自动创建人工跟进记录。
- **混合 RAG 与应用闭环：** 对知识条目按语义边界分块并保留重叠，使用 Ollama 本地 BGE-M3 生成向量写入 Milvus Lite；融合 BM25、字符 n-gram TF-IDF 和向量召回，以 RRF 合并后执行置信度门槛，并支持可选 BGE 二阶段重排。证据不足时拒答并建人工跟进；人工审核可将标准答案写回知识库。
- **可观测性：** 通过可选 Langfuse LangChain Callback 记录 LangGraph 调用链，并将应用 trace ID 与会话关联；未配置凭证时不发送外部遥测。

**技术栈：** Python、FastAPI、LangChain、LangGraph、DeepSeek Flash（可配置）、Ollama、BGE-M3、Milvus Lite、BM25、TF-IDF、RRF、FastEmbed BGE-Reranker（可选）、Langfuse（可选）、React、TypeScript、SQLAlchemy、Alembic、SQLite/PostgreSQL、Docker Compose。

## 面试时的实现边界

- 知识召回由 BGE-M3 + Milvus Lite、BM25 和字符 n-gram TF-IDF 组成并以 RRF 融合；FastEmbed BGE-Reranker 需单独下载模型并启用。没有声称经过 Recall@K 基准评估。
- DeepSeek Flash 是通过 OpenAI 兼容客户端的可选配置；本地无 API Key 时走确定性规则、检索和演示工具。本次验收使用本地演示模式，没有宣称验证外部模型调用。
- 订单工具只读 synthetic seed data；退款只作资格提示，不会调用真实商城、物流、支付或退款服务。
- 知识问答输出引用匹配到的知识条目；匹配置信度是查询词覆盖度与 RRF 排名形成的启发式分值，不是经过校准的概率。
- Docker Compose 提供 FastAPI、React/Nginx 与 PostgreSQL 的部署定义；本次实际启动验证使用 WSL Conda、SQLite 和 Vite/FastAPI 本地服务。当前没有登录/RBAC，适合本地或受保护的演示网络。
