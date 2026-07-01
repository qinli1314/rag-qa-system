# API 接口文档

> 完整接口请访问: http://localhost:8000/docs (Swagger UI)

## 接口分类

### 1. 系统接口
- `GET /` - 根路径
- `GET /health` - 健康检查

### 2. 问答接口
- `POST /qa/ask` - 智能问答（支持 use_advanced/use_cache/check_groundedness 开关）
- `POST /qa/compare` - 跨地区对比问答
- `POST /qa/ask/stream` - 流式问答（SSE）
- `POST /qa/feedback/{query_id}` - 提交反馈

### 2b. 多轮对话接口
- `POST /chat/ask` - 多轮对话（会话记忆 + 指代消解）
- `GET /chat/sessions/{session_id}` - 查看会话历史
- `POST /chat/sessions` - 新建会话

### 2c. Agent 智能体接口
- `POST /agent/ask` - Function Calling 智能体问答（返回思考过程 trace）

### 3. 文档管理
- `POST /documents/upload` - 上传文档
- `GET /documents/` - 文档列表
- `GET /documents/{id}` - 文档详情
- `DELETE /documents/{id}` - 删除文档
- `POST /documents/batch-import` - 批量导入

### 4. 统计分析
- `GET /stats/overview` - 系统概览
- `GET /stats/categories` - 分类统计
- `GET /stats/queries/recent` - 最近问答
- `GET /stats/queries/trend` - 问答趋势

## 核心接口详解

### POST /qa/ask - 智能问答

请求：
```json
{
  "question": "雄安新区如何申请落户？",
  "top_k": 5,
  "similarity_threshold": 0.7,
  "category": "政策法规",
  "user_id": "user_001"
}
```

响应：
```json
{
  "question": "雄安新区如何申请落户？",
  "answer": "根据《雄安新区户籍管理办法（试行）》第五条规定...",
  "sources": [
    {
      "document_id": 2,
      "document_title": "雄安新区户籍管理办法",
      "chunk_id": 8,
      "chunk_content": "申请人应携带以下材料到新区政务服务中心办理...",
      "similarity": 0.892,
      "department": "公安部门",
      "publish_date": "2026-01-15T00:00:00"
    }
  ],
  "response_time": 1.524,
  "query_id": 1001
}
```

### POST /qa/ask/stream - 流式问答

返回 SSE 事件流，事件类型：

| type | data | 说明 |
|------|------|------|
| sources | `[{...}]` | 检索到的来源（首先返回） |
| answer | `"片段文本"` | 回答增量内容 |
| done | `{"response_time": 1.5}` | 完成事件 |
| error | `{"message": "..."}` | 错误事件 |

JavaScript 调用示例：

```javascript
const response = await fetch('/qa/ask/stream', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({question: '如何在雄安落户？'})
});

const reader = response.body.getReader();
const decoder = new TextDecoder();

while (true) {
  const {value, done} = await reader.read();
  if (done) break;

  const text = decoder.decode(value);
  const lines = text.split('\n').filter(l => l.startsWith('data: '));

  for (const line of lines) {
    const event = JSON.parse(line.slice(6));
    if (event.type === 'sources') {
      console.log('来源:', event.data);
    } else if (event.type === 'answer') {
      process.stdout.write(event.data);
    }
  }
}
```

### POST /documents/upload - 上传文档

multipart/form-data 表单字段：

| 字段 | 类型 | 必填 | 说明 |
|-----|------|-----|------|
| file | File | ✅ | 文档文件 |
| title | string | ❌ | 文档标题（默认使用文件名） |
| category | string | ❌ | 分类 |
| department | string | ❌ | 发布部门 |

支持格式：`.txt` `.md` `.pdf` `.docx` `.doc`

文档上传后异步处理，可通过 `GET /documents/{id}` 查询 `status` 字段。

## 状态码

| 状态码 | 说明 |
|-------|------|
| 200 | 成功 |
| 400 | 请求参数错误 |
| 404 | 资源不存在 |
| 500 | 服务器内部错误 |
| 502 | 大模型调用失败 |

## 错误响应格式

```json
{
  "code": 400,
  "message": "不支持的文件格式: .xls",
  "detail": "..."
}
```
