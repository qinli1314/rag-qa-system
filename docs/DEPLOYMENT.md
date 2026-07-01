# 部署文档

> 快速本地启动 / 换机部署请优先看项目根目录的 [`启动指南.md`](../启动指南.md)，口径与当前环境（conda `rag_env`、端口 5433）一致。本文档侧重 Docker、生产部署、性能与运维。

## 一、本地开发部署

### 1.1 准备 PostgreSQL + pgvector

推荐用项目自带的 docker-compose（容器名 `xiongan-rag-db`，端口 5433）：

```bash
docker compose up -d db
```

### 1.2 安装项目

使用 conda 环境 `rag_env`（与项目当前环境一致）：

```bash
conda create -n rag_env python=3.12 -y
conda activate rag_env

pip install -r requirements.txt
cp .env.example .env
# 编辑 .env，配置 DASHSCOPE_API_KEY，并确认 DATABASE_URL 端口为 5433
```

### 1.3 初始化数据库

```bash
python scripts/init_db.py
python scripts/generate_sample_data.py
python scripts/import_documents.py --dir data/raw --auto-tag
```

### 1.4 启动服务

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## 二、Docker 部署

### 2.1 构建镜像

```bash
docker build -t xiong-an-rag:latest .
```

### 2.2 启动整体服务

```bash
docker-compose up -d
```

服务启动后：
- API: http://localhost:8000
- API 文档: http://localhost:8000/docs
- 数据库: localhost:5433

### 2.3 查看日志

```bash
docker-compose logs -f api
docker-compose logs -f db
```

## 三、生产部署

### 3.1 使用 Gunicorn + Uvicorn Worker

```bash
pip install gunicorn

gunicorn app.main:app \
  -w 4 \
  -k uvicorn.workers.UvicornWorker \
  -b 0.0.0.0:8000 \
  --timeout 120 \
  --access-logfile - \
  --error-logfile -
```

### 3.2 Nginx 反向代理

```nginx
upstream rag_backend {
    server 127.0.0.1:8000;
}

server {
    listen 80;
    server_name xiongan-rag.example.com;

    client_max_body_size 50M;

    location / {
        proxy_pass http://rag_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;

        # SSE 流式输出支持
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 300s;
    }

    location /docs {
        proxy_pass http://rag_backend;
    }
}
```

### 3.3 Systemd 服务

`/etc/systemd/system/xiongan-rag.service`:

```ini
[Unit]
Description=Xiong An RAG API Service
After=network.target postgresql.service

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/xiong-an-rag
EnvironmentFile=/opt/xiong-an-rag/.env
ExecStart=/opt/xiong-an-rag/venv/bin/gunicorn app.main:app \
    -w 4 -k uvicorn.workers.UvicornWorker \
    -b 0.0.0.0:8000 --timeout 120
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

启用服务：

```bash
sudo systemctl enable xiongan-rag
sudo systemctl start xiongan-rag
sudo systemctl status xiongan-rag
```

## 四、性能优化

### 4.1 PgVector 索引优化

针对 1000+ 文档（约 5 万分块）的规模：

```sql
-- 创建 IVFFlat 索引（适合中等规模）
CREATE INDEX idx_chunks_embedding_ivfflat
ON document_chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- 或者使用 HNSW 索引（更高精度，PG 16+）
CREATE INDEX idx_chunks_embedding_hnsw
ON document_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

### 4.2 数据库连接池

`.env` 中配置：

```
DB_POOL_SIZE=20
DB_MAX_OVERFLOW=40
```

### 4.3 通义千问 API 限流

- Embedding API：单次最多 10 条文本
- Generation API：QPS 限制按账号等级

建议：批量调用、本地缓存高频问题答案。

## 五、监控告警

### 5.1 关键指标

- 接口响应时间（< 2s）
- 检索准确率（用户反馈率）
- API 错误率（< 1%）
- 数据库连接数

### 5.2 日志收集

日志文件位置：
- 应用日志：`logs/app_YYYY-MM-DD.log`
- 错误日志：`logs/error_YYYY-MM-DD.log`

建议接入 ELK / Loki 进行集中管理。

## 六、备份恢复

### 6.1 数据库备份

```bash
docker exec pgvector pg_dump -U postgres xiong_an_rag > backup_$(date +%Y%m%d).sql
```

### 6.2 数据库恢复

```bash
docker exec -i pgvector psql -U postgres xiong_an_rag < backup_20260101.sql
```

### 6.3 文档文件备份

```bash
tar czf data_backup_$(date +%Y%m%d).tar.gz data/raw/
```

## 七、常见问题

**Q1: pgvector 扩展安装失败？**

A: 使用 `pgvector/pgvector:pg16` 官方 Docker 镜像，已预装扩展。

**Q2: 通义千问 API 调用超时？**

A: 检查网络、API Key 余额；调整 `tenacity` 重试参数。

**Q3: 检索结果相关性低？**

A:
- 调高 `SIMILARITY_THRESHOLD`（如 0.75）
- 减小 `CHUNK_SIZE` 提升分块粒度
- 启用混合检索（hybrid_search）

**Q4: 内存占用过高？**

A:
- 减小 `DB_POOL_SIZE`
- 限制 worker 数量
- 大文档分批处理
