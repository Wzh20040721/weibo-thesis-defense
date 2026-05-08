# Weibo Thesis Console

科技风实验控制台前端，基于 Vue 3 + Vite。

## 技术栈

- Vue 3 (Composition API)
- Vue Router 4
- Pinia (状态管理)
- Axios (HTTP 客户端)
- Vite (构建工具)
- js-yaml (YAML 解析)

## 目录结构

```
console/
├── public/
│   └── favicon.svg
├── src/
│   ├── api/
│   │   └── index.js       # API 调用封装
│   ├── components/        # 公共组件
│   ├── router.js          # 路由配置
│   ├── stores/
│   │   └── experiment.js  # 实验状态管理
│   ├── styles/
│   │   └── main.css       # 全局样式
│   ├── views/
│   │   ├── Dashboard.vue      # 仪表盘
│   │   ├── ConfigCenter.vue   # 配置中心
│   │   ├── ConfigDetail.vue   # 配置详情/编辑
│   │   ├── ExperimentRun.vue  # 实验运行
│   │   ├── ResultCenter.vue   # 结果中心
│   │   └── CacheCenter.vue    # 缓存中心
│   ├── App.vue
│   └── main.js
├── index.html
├── package.json
└── vite.config.js
```

## 安装与运行

```bash
# 安装依赖
npm install

# 开发模式
npm run dev

# 构建生产版本
npm run build

# 预览生产版本
npm run preview
```

## 页面说明

### 1. 仪表盘 (Dashboard)
- 可用配置列表
- 运行中的任务
- 最近实验结果
- 快捷操作入口

### 2. 配置中心 (Config Center)
- 配置列表浏览
- 新建/编辑/复制配置
- 快速启动实验

### 3. 配置详情 (Config Detail)
- 表单视图编辑配置
- YAML 原文查看
- 分 Tab 编辑（基本信息/标签/特征/模型/输出）

### 4. 实验运行 (Experiment Run)
- 当前/历史任务列表
- 状态监控（未启动/运行中/完成/失败）
- 阶段进度展示
- 实时日志查看
- 运行耗时统计

### 5. 结果中心 (Result Center)
- 历史归档列表
- 指标查看（Accuracy/Precision/Recall/F1）
- 配置快照
- 打开目录

### 6. 缓存中心 (Cache Center)
- 缓存项列表
- 大小/创建时间/访问次数
- 清空缓存

## API 接口

前端通过 `/api` 代理连接后端 FastAPI：

- `GET /api/configs` - 获取配置列表
- `GET /api/configs/:name` - 获取配置详情
- `POST /api/configs` - 创建配置
- `PUT /api/configs/:name` - 更新配置
- `GET /api/experiments` - 获取实验列表
- `POST /api/experiments/run` - 运行实验
- `POST /api/experiments/:id/stop` - 停止实验
- `GET /api/experiments/:id/logs` - 获取实验日志
- `GET /api/results` - 获取结果列表
- `GET /api/cache` - 获取缓存列表
- `POST /api/cache/clear` - 清空缓存

## 视觉风格

- 深色背景 (#1a1a2e)
- 墨蓝/冷青主色 (#16213e, #0f3460)
- 高亮色 (#e94560 红色, #00d9c0 薄荷绿)
- 卡片化布局
- JetBrains Mono 等宽字体
- 科技感控制台风格
