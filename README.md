# 京津冀政务文档智能问答系统

> 基于 RAG 技术的京津冀（北京 / 天津 / 雄安 / 石家庄）政务文档检索与智能问答平台

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15+-blue.svg)](https://www.postgresql.org)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 项目简介

面向求职者、政府工作人员和企业的智能政务文档问答系统，覆盖京津冀核心地区，基于 RAG（Retrieval-Augmented Generation）技术构建。

**支持地区**：

| 地区 | 代码 | 重点政策 |
|-----|------|---------|
| 北京市 | `beijing` | 积分落户、人才引进、中关村创业 |
| 天津市 | `tianjin` | 海河英才、自贸区、人才公寓 |
| 雄安新区 | `xiongan` | 户籍开放、雄才计划、营商环境 |
| 石家庄市 | `shijiazhuang` | 落户开放、人才绿卡、青年创业 |

**核心能力**：

- 自动解析、分块、向量化政务文档
- 单地区检索：精准回答某地区政策问题
- **跨地区对比**：智能对比多地区政策异同（求职决策利器）
- 完整来源溯源，引用明确可信
- 流式输出（SSE）+ 反馈机制

**进阶大模型能力**（详见 [高级特性](#高级特性)）：

- 🔁 **两阶段检索**：粗召回 + Cross-Encoder 重排序（gte-rerank-v2）
- ✍️ **查询改写 + HyDE**：多查询扩展 + 假设性文档嵌入，RRF 倒数排名融合
- 💬 **多轮对话记忆**：会话上下文 + 指代消解（"那雄安呢"自动补全）
- 🤖 **Agent 智能体**：Function Calling 工具路由 + ReAct 推理链
- 📊 **RAG 评估体系**：LLM-as-judge 三维度评估（忠实度/相关性/上下文精度）
- ⚡ **语义缓存**：相似问题向量命中，省 token、降延迟
- 🛡️ **幻觉检测**：答案 grounding 自检，输出可信度评分

## 技术架构

```
                          ┌──────────────────────────────────────────┐
   用户 ──▶  FastAPI  ──▶ │  问答模式路由                              │
                          │  /qa  ·  /chat（多轮）  ·  /agent（智能体）│
                          └──────────────────────────────────────────┘
                                          │
                ┌─────────────────────────┼──────────────────────────┐
                ▼                         ▼                          ▼
        ┌──────────────┐       ┌────────────────────┐      ┌─────────────────┐
        │  语义缓存     │       │   高级检索流水线    │      │ Agent 工具编排   │
        │ (命中直接返回)│       │  改写→多路召回      │      │ Function Calling │
        └──────────────┘       │  →RRF融合→Rerank    │      └─────────────────┘
                                └────────────────────┘
                                          │
                                          ▼
                          ┌──────────────────────────────┐
                          │  PgVector 向量检索（按地区）   │
                          │  text-embedding-v3 (1024维)   │
                          └──────────────────────────────┘
                                          │
                                          ▼
                          通义千问 qwen-plus 生成  ──▶  幻觉检测（grounding 自检）
```

## 技术栈

| 层级 | 技术 | 说明 |
|-----|------|------|
| Web 框架 | FastAPI 0.115 | 高性能异步 API |
| 大模型 | 通义千问 qwen-plus | 对话生成（OpenAI 兼容协议）|
| 向量化 | text-embedding-v3 | 1024 维向量 |
| 重排序 | gte-rerank-v2 | Cross-Encoder 两阶段精排 |
| 向量数据库 | PostgreSQL + PgVector | 语义检索 + 语义缓存 |
| 检索增强 | Multi-Query / HyDE / RRF | 查询改写与多路融合 |
| 智能体 | Function Calling (ReAct) | 工具路由，无框架手写 |
| 评估 | LLM-as-judge (对标 RAGAS) | 忠实度/相关性/上下文精度 |
| ORM | SQLAlchemy 2.0 | 数据库映射 |
| 日志 | Loguru | 结构化日志 |
| 容错 | tenacity | 指数退避重试 + 全链路降级 |

## 快速开始

### 1. 启动 PostgreSQL + pgvector

```bash
docker run -d --name pgvector \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=xiong_an_rag \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### 2. 安装依赖

```bash
python -m venv venv
venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

### 3. 配置 API Key

复制 `.env.example` 为 `.env`，填入阿里云百炼 API Key：

```
DASHSCOPE_API_KEY=sk-xxx你的key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

> 申请地址：https://bailian.console.aliyun.com/

### 4. 初始化 + 导入示例

```bash
python scripts/init_db.py                                       # 建表
python scripts/generate_sample_data.py                          # 检查示例数据
python scripts/import_documents.py --dir data/raw --auto-tag    # 按目录结构自动打标签导入
```

### 5. 启动服务

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

访问 http://localhost:8000/docs 即可在 Swagger UI 上测试。

### 6. 打开演示前端

直接用浏览器打开项目根目录的 `demo.html`（无需构建），即可体验三大高级能力：

- **💬 多轮对话**：聊天气泡式交互，先问一地、再用"那雄安呢？"追问，页面会高亮显示**指代消解**改写后的完整问题
- **🤖 Agent 智能体**：可视化展示 Function Calling 的「思考-工具调用」链路（调了哪个工具、传了什么参数、拿到什么结果）
- **🔍 高级问答**：可勾选高级检索 / 语义缓存 / 幻觉检测开关，结果展示重排序分数、缓存命中、答案可信度评分

> 服务已开启 CORS（`allow_origins=["*"]`），`demo.html` 用 `file://` 直接打开即可调用本地 8000 端口。
> 旧版 `frontend.html` 仅含单地区/对比问答的基础演示。

## API 使用示例

### 单地区问答

```bash
curl -X POST http://localhost:8000/qa/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "本科毕业生如何在天津落户？",
    "region": "tianjin",
    "top_k": 5
  }'
```

### 跨地区对比问答（新功能）

```bash
curl -X POST http://localhost:8000/qa/compare \
  -H "Content-Type: application/json" \
  -d '{
    "question": "对比四地的人才落户政策",
    "regions": ["beijing", "tianjin", "xiongan", "shijiazhuang"],
    "top_k": 3
  }'
```

返回示例：

```json
{
  "question": "对比四地的人才落户政策",
  "regions": ["beijing", "tianjin", "xiongan", "shijiazhuang"],
  "answer": "## 四地人才落户政策对比\n\n### 北京市\n- 实行积分落户...\n\n### 天津市\n- 海河英才计划...\n\n### 总结\n\n| 维度 | 北京 | 天津 | 雄安 | 石家庄 |\n...",
  "region_results": [
    {"region": "beijing", "region_name": "北京市", "sources": [...]},
    {"region": "tianjin", "region_name": "天津市", "sources": [...]}
  ],
  "response_time": 4.231
}
```

### 上传文档

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@policy.pdf" \
  -F "title=某政策文件" \
  -F "region=beijing" \
  -F "category=人才引进"
```

### 查看地区分布

```bash
curl http://localhost:8000/stats/regions/distribution
```

## 数据组织

示例数据按"地区/分类/文档"目录组织：

```
data/raw/
├── beijing/         # 北京市
│   ├── 落户政策/
│   ├── 人才引进/
│   └── 创业扶持/
├── tianjin/         # 天津市
│   ├── 落户政策/
│   ├── 人才引进/
│   └── 营商环境/
├── xiongan/         # 雄安新区
│   ├── 落户政策/
│   ├── 人才引进/
│   └── 营商环境/
└── shijiazhuang/    # 石家庄市
    ├── 落户政策/
    ├── 人才引进/
    └── 创业扶持/
```

使用 `--auto-tag` 导入时，目录名自动作为 region 和 category 标签。

## 完整接口列表

| 接口 | 方法 | 说明 |
|-----|------|------|
| `/qa/ask` | POST | 单地区智能问答（支持高级检索/缓存/幻觉检测开关）|
| `/qa/compare` | POST | 跨地区对比问答 |
| `/qa/ask/stream` | POST | 流式问答（SSE）|
| `/qa/feedback/{id}` | POST | 提交反馈 |
| `/chat/ask` | POST | **多轮对话问答**（会话记忆 + 指代消解）|
| `/chat/sessions/{id}` | GET | 查看会话历史 |
| `/chat/sessions` | POST | 新建会话 |
| `/agent/ask` | POST | **Agent 智能体问答**（Function Calling + 思考过程）|
| `/documents/upload` | POST | 上传文档 |
| `/documents/` | GET | 文档列表（按地区筛选）|
| `/documents/batch-import` | POST | 批量导入 |
| `/stats/overview` | GET | 系统概览 |
| `/stats/regions` | GET | 支持的地区列表 |
| `/stats/regions/distribution` | GET | 各地区文档分布 |
| `/stats/categories` | GET | 分类统计 |
| `/stats/queries/recent` | GET | 最近问答 |
| `/stats/queries/trend` | GET | 问答趋势 |

## 高级特性

> 这些是项目在基础 RAG 之上实现的进阶大模型工程能力，每一项都是独立的技术点。

### 1. 两阶段检索（粗召回 + 重排序）

向量检索是「粗排」——用单个向量代表整段文本，快但有损；重排序是「精排」——用 Cross-Encoder（`gte-rerank-v2`）把「问题+文档」成对打分，精度远高于余弦相似度。

```
问题 → 向量/多路召回 top-20（快）→ Rerank 精排 top-5（准）→ LLM 生成
```

代码：`app/services/rerank_service.py`。rerank 不可用时**自动降级**回向量排序，不阻塞用户。

### 2. 查询改写 + HyDE + RRF 融合

- **Multi-Query**：LLM 把一个问题扩展成多个等价问法，覆盖更多表述角度
- **HyDE**：先让 LLM 生成「假设性答案」，用它的向量去检索（答案与文档风格更接近，召回更准）
- **RRF**：用倒数排名融合 `score = Σ 1/(k+rank)` 合并多路结果，天然抗量纲差异

代码：`app/services/query_transform_service.py`。开启方式：`/qa/ask` 传 `use_advanced: true`。

### 3. 多轮对话记忆 + 指代消解

多轮对话里用户会省略和指代（"那雄安呢"）。系统先用 LLM 结合历史把追问**改写成独立完整问题**（"雄安新区的落户条件是什么？"）再检索，解决追问检索不到的问题。

代码：`app/services/chat_service.py`。响应里 `rewritten_query` 字段暴露改写结果。

```bash
# 首轮（不传 session_id，响应会返回新建的 session_id）
curl -X POST http://localhost:8000/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "天津本科生怎么落户？"}'

# 追问（带上 session_id，"那雄安呢" 会被自动补全）
curl -X POST http://localhost:8000/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "那雄安呢？", "session_id": "上一步返回的id"}'
```

### 4. Agent 智能体（Function Calling）

不再固定走「检索→生成」，而是让 LLM 自主判断意图、选择工具（单地区检索 / 跨地区对比 / 统计查询 / 地区列表），执行后回填结果再决策，直到给出答案——即 ReAct 范式。**纯手写工具循环，不依赖任何 Agent 框架**。

代码：`app/services/agent_service.py`。响应 `trace` 字段返回完整「思考-行动」链路。

```bash
curl -X POST http://localhost:8000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "对比北京和雄安的人才引进政策"}'
# Agent 会自动选择 compare_regions 工具
```

### 5. RAG 评估体系（LLM-as-judge）

用 LLM 当裁判，对标 RAGAS 框架做三维度评估：

| 指标 | 含义 |
|------|------|
| 忠实度 Faithfulness | 答案论断能否从检索资料找到依据（抗幻觉）|
| 答案相关性 Answer Relevancy | 答案是否切题回应问题 |
| 上下文精度 Context Precision | 检索资料与问题的相关程度（检索质量）|

```bash
python scripts/evaluate_rag.py --compare   # 对比基础检索 vs 高级检索
# 报告输出到 docs/EVALUATION_RESULT.md
```

代码：`app/services/evaluation_service.py` + `scripts/evaluate_rag.py`。详见 [docs/EVALUATION.md](docs/EVALUATION.md)。

### 6. 语义缓存

把问题向量化做缓存键，新问题与历史问题向量相似度 ≥ 0.92 即命中，直接返回历史答案，跳过检索和 LLM 生成。解决「换个说法的同一问题反复打 LLM」的浪费。

代码：`app/services/cache_service.py`（基于 PgVector，按地区隔离作用域）。

### 7. 幻觉检测

问答时实时校验答案是否「有据可依」（grounded in context），输出可信度评分。开启方式：`/qa/ask` 传 `check_groundedness: true`。

## 性能指标

| 指标 | 目标值 |
|-----|-------|
| 文档支持量 | 1000+ |
| 检索准确率 | 90%+ |
| 单次问答响应 | < 2s |
| 跨地区对比响应 | < 5s |
| 并发支持 | 100 QPS |

## 项目特性

- 支持多格式文档（TXT/PDF/DOCX/MD）
- 中文友好的语义分块
- 向量检索 + 关键词检索的混合检索
- 两阶段检索（粗召回 + Cross-Encoder 重排序）
- 查询改写 + HyDE + RRF 多路融合
- 多轮对话记忆 + 指代消解
- Agent 智能体（Function Calling 工具路由）
- RAG 评估体系（LLM-as-judge）+ 语义缓存 + 幻觉检测
- 流式输出（SSE）
- 完整的来源溯源（含地区标签）
- 用户反馈机制 + 详细的统计分析
- **跨地区政策对比**（求职决策利器）
- 全链路降级容错（增强环节失败自动回退，不阻塞用户）

## 简历技术点参考

> 以下话术可直接用于简历项目描述，按 STAR 原则组织。

- 基于 **FastAPI + PostgreSQL/pgvector + 通义千问** 设计并实现了一套面向京津冀政务政策的检索增强生成（RAG）问答系统，覆盖文档解析、中文语义分块、向量化入库、语义检索、答案生成的完整链路。
- 实现 **两阶段检索架构**：在向量粗召回基础上引入 Cross-Encoder 重排序模型（gte-rerank-v2），并设计自动降级机制保证重排序不可用时无损回退；通过离线评估验证综合得分较单路向量检索提升。
- 设计 **查询改写流水线**：结合 Multi-Query 多查询扩展与 HyDE 假设性文档嵌入做多路召回，使用 RRF 倒数排名融合算法合并结果，缓解「问题-文档向量不对齐」问题，提升召回覆盖率。
- 实现 **多轮对话引擎**：通过 LLM 指代消解将上下文相关的追问改写为独立问题（history-aware query rewriting），解决多轮场景下省略与指代导致的检索失效。
- 基于 **Function Calling 手写 ReAct 智能体**：定义检索、对比、统计等工具，由 LLM 自主完成意图识别与工具编排，并输出可解释的思考链路（reasoning trace）。
- 搭建 **RAG 评估体系**：基于 LLM-as-judge 实现忠实度、答案相关性、上下文精度三维度自动评估（对标 RAGAS），支持版本间横向对比，量化检索与生成质量。
- 引入 **语义缓存与幻觉检测**：以问题向量为键做相似命中缓存，降低高频重复问题的 token 消耗与延迟；通过 grounding 自检为答案输出可信度评分。

## License

MIT License
