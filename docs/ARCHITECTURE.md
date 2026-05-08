# 可视化实验控制系统 - 技术架构文档

## 1. 技术方案推荐

### 推荐方案: FastAPI + 原生HTML/JS

**选择理由**:
| 方案 | 优点 | 缺点 |
|------|------|------|
| FastAPI + Vue/React | 组件化、可复用 | 需要前端构建环境、重量级 |
| FastAPI + 原生HTML/JS | 轻量、无需构建、学习成本低、单用户足够 | 界面复用性稍差 |
| Streamlit/Gradio | 快速开发 | 定制性弱、不够轻量 |

**结论**: 对于本地单用户轻量工具，原生HTML/JS + FastAPI 是最小可行方案，避免了Node.js构建环境依赖。

---

## 2. 最小可行架构

```
┌─────────────────────────────────────────────────────────────┐
│                      Browser (HTML/JS)                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ Config Panel│  │ Progress    │  │ Results Viewer      │  │
│  │ - 列表选择   │  │ - 实时状态   │  │ - 缓存结果          │  │
│  │ - 参数编辑   │  │ - 阶段显示   │  │ - 归档结果          │  │
│  │ - 保存配置   │  │ - 日志流     │  │ - 指标展示          │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP/REST
┌───────────────────────────▼─────────────────────────────────┐
│                    FastAPI Backend                            │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ /api/exper  │  │ /api/runs   │  │ /api/results        │  │
│  │ - list      │  │ - start     │  │ - list              │  │
│  │ - get/<id>  │  │ - status    │  │ - get/<path>        │  │
│  │ - update    │  │ - logs      │  │ - metrics           │  │
│  │ - save      │  │ - cancel    │  │                     │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
│                              │                                │
│  ┌───────────────────────────▼───────────────────────────┐  │
│  │              ExperimentOrchestrator                     │  │
│  │  - 封装 ExperimentRunner                               │  │
│  │  - 后台线程执行                                        │  │
│  │  - 进度状态管理 (通过状态文件)                          │  │
│  │  - 日志收集                                            │  │
│  └───────────────────────────┬───────────────────────────┘  │
└──────────────────────────────┼───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│                    Existing Framework                         │
│  ┌─────────────────────────────────────────────────────────┐│
│  │ ExperimentRunner    ExperimentArchive    ConfigLoader  ││
│  └─────────────────────────────────────────────────────────┘│
└──────────────────────────────────────────────────────────────┘
```

---

## 3. API 接口设计

### 3.1 实验配置接口

| 方法 | 路径 | 描述 | 请求体 | 响应 |
|------|------|------|--------|------|
| GET | `/api/experiments` | 获取所有实验配置列表 | - | `{configs: [{id, name, version}]}` |
| GET | `/api/experiments/{name}` | 获取指定实验配置 | - | `ExperimentConfig` |
| PUT | `/api/experiments/{name}` | 更新实验配置 | `ExperimentConfig` | `{success: true}` |
| POST | `/api/experiments` | 创建新实验配置 | `ExperimentConfig` | `{id: "new_config"}` |
| GET | `/api/experiments/{name}/yaml` | 获取YAML格式配置 | - | `text/yaml` |

### 3.2 实验运行接口

| 方法 | 路径 | 描述 | 请求体 | 响应 |
|------|------|------|--------|------|
| POST | `/api/runs/start` | 启动实验 | `{config_name: string}` | `{run_id: string, status: "running"}` |
| GET | `/api/runs/{run_id}/status` | 获取运行状态 | - | `{status, stage, progress, elapsed}` |
| GET | `/api/runs/{run_id}/logs` | 获取运行日志 | `?stream=true` | 日志流 或 `[{timestamp, level, message}]` |
| POST | `/api/runs/{run_id}/cancel` | 取消运行 | - | `{success: true}` |

### 3.3 结果查看接口

| 方法 | 路径 | 描述 | 响应 |
|------|------|------|------|
| GET | `/api/results` | 获取所有实验结果列表 | `{results: [{name, version, timestamp, metrics}]}` |
| GET | `/api/results/{path}` | 获取指定结果详情 | `ResultDetail` |
| GET | `/api/results/{path}/metrics` | 获取指标数据 | `{metrics: {...}}` |
| GET | `/api/results/{path}/config` | 获取实验配置快照 | `ExperimentConfig` |

### 3.4 数据模型

```python
# ExperimentConfig (同现有 loader.py)
{
    "experiment_name": str,
    "experiment_version": str,
    "description": str,
    "data_version": str,
    "labeling": {...},
    "features": {...},
    "data_split": {...},
    "model": {...},
    "output_dir": str,
    "save_predictions": bool,
    "save_model": bool,
    "save_plots": bool
}

# RunStatus
{
    "run_id": str,
    "config_name": str,
    "status": "pending" | "running" | "completed" | "failed" | "cancelled",
    "stage": "load_data" | "build_labels" | "split_data" | "build_features" | "train_model" | "evaluate" | "archive",
    "progress": float,  # 0.0 - 1.0
    "elapsed_seconds": float,
    "started_at": str,
    "error": str | null
}

# ExperimentResult
{
    "path": str,
    "name": str,
    "version": str,
    "timestamp": str,
    "metrics": dict,
    "config": ExperimentConfig
}
```

---

## 4. 数据流设计

### 4.1 实验启动流程

```
用户点击"启动" → POST /api/runs/start
                    │
                    ▼
           Backend创建 run_id
           写入状态文件: runs/{run_id}/status.json
                    │
                    ▼
           后台线程启动 → ExperimentRunner.run()
                    │
          ┌─────────┼─────────┐
          ▼         ▼         ▼
      load_data  build_    build_
                    labels   features
          │         │         │
          └─────────┼─────────┘
                    ▼
              train_model
                    │
                    ▼
               evaluate
                    │
                    ▼
                archive (使用现有 ExperimentArchive)
                    │
                    ▼
           更新状态文件: runs/{run_id}/status.json → completed
```

### 4.2 进度追踪机制

**方案**: 基于文件的状态轮询 (避免WebSocket复杂度)

```
1. 状态文件: runs/{run_id}/status.json
   - Backend定期更新 (每个stage完成后)
   - Frontend每2秒轮询 /api/runs/{run_id}/status

2. 日志文件: runs/{run_id}/logs/live.log
   - ExperimentArchive.log() 同时写入此文件
   - Frontend通过 /api/runs/{run_id}/logs 读取
```

### 4.3 结果目录结构

保持现有结构不变:

```
experiments/results/
├── {experiment_name}_{version}/
│   └── {timestamp}/              # 实际实验结果
│       ├── configs/
│       ├── metrics/
│       ├── predictions/
│       ├── models/
│       ├── plots/
│       ├── logs/
│       └── metadata.json
```

**新增运行时目录**:

```
experiments/runs/
└── {run_id}/
    ├── status.json              # 运行状态
    └── logs/
        └── live.log             # 实时日志
```

---

## 5. 目录结构建议

```
D:/LearningResources/毕业论文/
├── src/
│   └── weibo_thesis/
│       ├── ...existing modules...
│       └── web/                  # 新增: Web服务模块
│           ├── __init__.py
│           ├── main.py          # FastAPI应用入口
│           ├── orchestrator.py  # 实验编排器
│           ├── state.py         # 状态管理
│           └── routers/
│               ├── __init__.py
│               ├── experiments.py
│               ├── runs.py
│               └── results.py
├── web/                         # 新增: 前端资源
│   ├── index.html
│   ├── static/
│   │   ├── style.css
│   │   └── app.js
│   └── templates/
├── configs/
│   └── experiments/             # 现有实验配置
├── experiments/
│   ├── results/                 # 现有实验结果
│   └── runs/                    # 新增: 运行时状态
└── docs/
    └── ARCHITECTURE.md         # 本文档
```

---

## 6. 依赖最小化

```yaml
# requirements-web.txt
fastapi>=0.100,<1.0
uvicorn[standard]>=0.23,<1.0
pyyaml>=6.0
```

**无需新增数据库**: 使用现有YAML配置 + 文件系统状态

---

## 7. 关键实现要点

### 7.1 后台实验执行

```python
# orchestrator.py
import asyncio
import threading
from pathlib import Path

class ExperimentOrchestrator:
    def __init__(self):
        self._runs: dict[str, RunState] = {}
        self._executor = ThreadPoolExecutor(max_workers=1)  # 串行执行

    async def start_run(self, config_name: str) -> str:
        run_id = generate_run_id()
        # 创建状态文件
        # 提交后台任务
        self._executor.submit(self._run_experiment, run_id, config_name)
        return run_id

    def _run_experiment(self, run_id: str, config_name: str):
        # 使用现有 ExperimentRunner
        runner = ExperimentRunner(config_path)
        # 定期更新状态文件
        for stage in stages:
            runner.execute_stage()
            self._update_status(run_id, stage)
```

### 7.2 进度轮询端点

```python
# runs.py
@router.get("/{run_id}/status")
async def get_run_status(run_id: str):
    status_path = Path(f"experiments/runs/{run_id}/status.json")
    if not status_path.exists():
        raise HTTPException(404, "Run not found")
    return json.loads(status_path.read_text())

@router.get("/{run_id}/logs")
async def get_run_logs(run_id: str, stream: bool = False):
    log_path = Path(f"experiments/runs/{run_id}/logs/live.log")
    if stream:
        return StreamingResponse(read_log_lines(log_path))
    return [{"line": l} for l in log_path.read_text().splitlines()]
```

### 7.3 前端简单轮询

```javascript
// app.js
async function pollStatus(runId) {
    const res = await fetch(`/api/runs/${runId}/status`);
    const status = await res.json();
    updateProgressUI(status);

    if (status.status === 'running') {
        setTimeout(() => pollStatus(runId), 2000);
    }
}
```

---

## 8. 部署方式

```bash
# 启动服务
cd D:/LearningResources/毕业论文
uvicorn src.weibo_thesis.web.main:app --reload --port 8765

# 访问
http://localhost:8765
```

---

## 9. 实施计划

| 阶段 | 任务 | 优先级 |
|------|------|--------|
| 1 | 创建 web 模块基础结构 | P0 |
| 2 | 实现 `/api/experiments` 读写接口 | P0 |
| 3 | 实现 `/api/runs` 启动与状态接口 | P0 |
| 4 | 创建基础HTML前端框架 | P1 |
| 5 | 实现实验进度实时显示 | P1 |
| 6 | 实现结果查看功能 | P2 |
| 7 | 配置管理与YAML导入导出 | P2 |
