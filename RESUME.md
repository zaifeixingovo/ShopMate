# ShopMate 简历描述

## 简历项目经历

**ShopMate 电商智能客服 Agent｜个人项目**

独立实现电商智能客服工作台，覆盖多轮接待、物流查询、售后规则问答和人工复核；低风险证据不足时先澄清，仅对明确人工请求、投诉或安全/资金等高风险事项转接。

- **Agent 与业务规则：** 使用 LangGraph 按意图分流至知识问答、订单查询、退款资格提示或人工转接；订单号缺失时保存待补充意图，收到订单号后续跑，并校验顾客 ID 后查询演示订单。
- **混合检索与安全兜底：** 实现 BM25 关键词与字符 n-gram TF-IDF 双路召回，以 RRF 融合并按查询覆盖度筛选；回答附知识来源。低风险无命中时请求补充信息，不自动创建人工工单；明确人工请求、投诉和高风险问题进入复核。
- **应用与数据闭环：** FastAPI 通过 SSE 推送回答，React/TypeScript 实现会话、知识库和问题池工作台；SQLAlchemy/Alembic 管理持久化，人工审核后将答复写入知识库。支持 SQLite 本地运行与 PostgreSQL Docker Compose 部署。

**技术栈：** Python、FastAPI、LangChain、LangGraph、React、TypeScript、BM25、TF-IDF、RRF、SQLAlchemy、Alembic、SQLite/PostgreSQL、Docker Compose。

## 面试时的实现边界

- 知识召回是本项目实现的 BM25 + 字符 n-gram TF-IDF + RRF；它不是 Milvus/BGE 向量检索，也没有声称经过 Recall@K 基准评估。
- DeepSeek Flash 是通过 OpenAI 兼容客户端的可选配置；本地无 API Key 时走确定性规则、检索和演示工具。本次验收使用本地演示模式，没有宣称验证外部模型调用。
- 订单工具只读 synthetic seed data；退款只作资格提示，不会调用真实商城、物流、支付或退款服务。
- 知识问答输出引用匹配到的知识条目；匹配置信度是查询词覆盖度与 RRF 排名形成的启发式分值，不是经过校准的概率。
- Docker Compose 提供 FastAPI、React/Nginx 与 PostgreSQL 的部署定义；本次实际启动验证使用 WSL Conda、SQLite 和 Vite/FastAPI 本地服务。当前没有登录/RBAC，适合本地或受保护的演示网络。
