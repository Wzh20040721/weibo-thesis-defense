# 实验控制台视觉规范文档

## 1. 视觉方向说明

### 1.1 设计定位

**设计意象**: 研究工程控制台 / 实验室仪器面板 / 科研数据看板

区别于 AI 产品常见的"大紫大蓝渐变+赛博霓虹"风格，本设计强调：
- 克制、专业、工具感
- 像真实的工程设备控制面板，而非虚拟 AI 助手
- 信息密度适中，层次分明

### 1.2 色彩系统

#### 主色调

| 用途 | 色值 | 说明 |
|------|------|------|
| 背景深色 | `#1A1D23` | 主背景，沉稳深灰 |
| 背景次深 | `#22262E` | 卡片背景 |
| 背景浅色 | `#2A2F38` | 悬停状态、输入框 |
| 边框色 | `#363C47` | 分隔线、卡片边框 |
| 文字主色 | `#E8EAED` | 主要文字 |
| 文字次色 | `#9AA0A9` | 次要文字、标签 |
| 文字暗色 | `#5C6370` | 禁用文字、占位符 |

#### 强调色（科技冷调）

| 用途 | 色值 | 说明 |
|------|------|------|
| 主强调色 | `#4ECDC4` | 冷青色，主要操作 |
| 次强调色 | `#45B7AA` | 强调色悬停 |
| 辅助色 | `#6C7A89` | 次要按钮、图标 |

#### 状态色

| 状态 | 色值 | 说明 |
|------|------|------|
| 未启动 / Idle | `#5C6370` | 灰色 |
| 运行中 / Running | `#4ECDC4` | 冷青色（同主强调） |
| 完成 / Completed | `#7CB342` | 冷绿色 |
| 失败 / Failed | `#EF5350` | 柔和红色 |
| 警告 / Warning | `#FFA726` | 橙色 |

### 1.3 字体系统

| 用途 | 字体 | 备选 |
|------|------|------|
| 标题 H1 | `JetBrains Mono`, `Consolas`, monospace | 等宽字体，强化工程感 |
| 标题 H2/H3 | `Inter`, `PingFang SC`, sans-serif | 清晰可读 |
| 正文 | `Inter`, `PingFang SC`, sans-serif | - |
| 代码/数值 | `JetBrains Mono`, `Consolas`, monospace | - |
| 标签/徽章 | `Inter`, medium weight | - |

### 1.4 空间系统

| 元素 | 数值 |
|------|------|
| 基础间距单位 | `4px` |
| 页面边距 | `24px` |
| 卡片内边距 | `16px` |
| 卡片间距 | `16px` |
| 组件圆角 | `6px`（小）、`8px`（中）、`12px`（大） |
| 阴影 | `0 2px 8px rgba(0,0,0,0.3)` 轻微阴影 |

---

## 2. 页面布局

### 2.1 整体布局

```
+----------------------------------------------------------+
|  [Logo/Title]              [Nav Tabs]        [User/Settings] |
+----------------------------------------------------------+
|                                                            |
|   [页面内容区 - 卡片化布局]                                  |
|                                                            |
|   左侧边栏(可选)    主内容区    右侧面板(可选)              |
|                                                            |
+----------------------------------------------------------+
|  [状态栏: 实验状态 | 运行时间 | 系统信息]                    |
+----------------------------------------------------------+
```

### 2.2 Dashboard 首页

```
+--------------------------------------------------+
|  欢迎回来 / 系统概览                                |
+--------------------------------------------------+
|  [统计卡片]  [统计卡片]  [统计卡片]  [统计卡片]      |
|   总实验数    运行中      完成       失败         |
+--------------------------------------------------+
|  [最近实验列表卡片]           |  [快捷操作卡片]     |
|  - 实验项1                   |  + 新建实验        |
|  - 实验项2                   |  + 导入配置        |
|  - 实验项3                   |  + 查看报告        |
+--------------------------------------------------+
|  [系统监控卡片]                                   |
|  CPU / 内存 / GPU 进度条                          |
+--------------------------------------------------+
```

### 2.3 配置页

```
+--------------------------------------------------+
|  实验配置                              [保存] [运行]|
+--------------------------------------------------+
|  [基本信息卡片]                                   |
|  实验名称: [_______________]                      |
|  描述:     [_______________]                      |
+--------------------------------------------------+
|  [数据集配置卡片]        |  [模型配置卡片]         |
|  数据路径: [...]        |  模型类型: [下拉▼]     |
|  划分比例: [_____]      |  超参数: [...]         |
+--------------------------------------------------+
|  [特征工程卡片]                                 |
|  勾选: [ ] 特征A  [ ] 特征B  [ ] 特征C           |
+--------------------------------------------------+
|  [高级设置折叠面板]                              |
```

### 2.4 运行页

```
+--------------------------------------------------+
|  实验: experiment_001              [停止] [日志] |
+--------------------------------------------------+
|  [运行状态大卡片]                                 |
|  状态: 运行中 ●                                  |
|  进度: [========--------] 60%                    |
|  当前阶段: Training Epoch 12/20                  |
|  运行时间: 00:15:32                              |
+--------------------------------------------------+
|  [实时指标卡片]          |  [日志输出卡片]        |
|  Loss: 0.234            |  [滚动日志区域]        |
|  Accuracy: 92.3%        |  2026-04-21 10:15...   |
|  F1: 0.891              |  2026-04-21 10:15...   |
+--------------------------------------------------+
|  [训练曲线图表卡片]                               |
```

### 2.5 结果页

```
+--------------------------------------------------+
|  实验结果: experiment_001        [导出] [对比]   |
+--------------------------------------------------+
|  [结果摘要卡片]                                   |
|  最终准确率: 94.2%  |  F1: 0.938  |  耗时: 45min |
+--------------------------------------------------+
|  [评估指标表格卡片]                               |
|  +--------+----------+---------+--------+       |
|  | Class  | Precision| Recall  | F1     |       |
|  +--------+----------+---------+--------+       |
|  | 0      | 0.93     | 0.95    | 0.94   |       |
|  | 1      | 0.91     | 0.89    | 0.90   |       |
|  +--------+----------+---------+--------+       |
+--------------------------------------------------+
|  [可视化卡片]                                     |
|  [混淆矩阵图]    [ROC曲线]    [特征重要性]        |
+--------------------------------------------------+
```

---

## 3. 组件设计

### 3.1 卡片 (Card)

```css
/* 基础卡片 */
.card {
  background: #22262E;
  border: 1px solid #363C47;
  border-radius: 8px;
  padding: 16px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.2);
}

/* 卡片悬停 */
.card:hover {
  border-color: #4ECDC4;
  box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}

/* 卡片标题 */
.card-title {
  font-family: 'Inter', sans-serif;
  font-size: 14px;
  font-weight: 600;
  color: #E8EAED;
  margin-bottom: 12px;
  padding-bottom: 8px;
  border-bottom: 1px solid #363C47;
}
```

### 3.2 按钮 (Button)

| 类型 | 默认 | 悬停 | 禁用 |
|------|------|------|------|
| 主按钮 | 背景: `#4ECDC4` 文字: `#1A1D23` | 背景: `#45B7AA` | 背景: `#363C47` 文字: `#5C6370` |
| 次按钮 | 背景: `transparent` 边框: `#4ECDC4` 文字: `#4ECDC4` | 背景: `rgba(78,205,196,0.1)` | 边框: `#363C47` 文字: `#5C6370` |
| 危险按钮 | 背景: `#EF5350` 文字: `#FFFFFF` | 背景: `#D84340` | 背景: `#363C47` 文字: `#5C6370` |

```css
/* 按钮基础样式 */
.btn {
  font-family: 'Inter', sans-serif;
  font-size: 14px;
  font-weight: 500;
  padding: 8px 16px;
  border-radius: 6px;
  border: none;
  cursor: pointer;
  transition: all 0.2s ease;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
```

### 3.3 状态标签 (Status Badge)

```
┌──────────┐
│ ● Idle   │  灰色 #5C6370
└──────────┘

┌──────────┐
│ ● Running│  冷青 #4ECDC4
└──────────┘

┌───────────┐
│ ● Completed│ 冷绿 #7CB342
└───────────┘

┌─────────┐
│ ● Failed │ 红色 #EF5350
└─────────┘
```

```css
.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: 'Inter', sans-serif;
  font-size: 12px;
  font-weight: 500;
  padding: 4px 10px;
  border-radius: 12px;
  background: rgba(92, 99, 112, 0.2);
  color: #9AA0A9;
}

.badge.running {
  background: rgba(78, 205, 196, 0.15);
  color: #4ECDC4;
}

.badge.completed {
  background: rgba(124, 179, 66, 0.15);
  color: #7CB342;
}

.badge.failed {
  background: rgba(239, 83, 80, 0.15);
  color: #EF5350;
}

.badge::before {
  content: '';
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}
```

### 3.4 进度条 (Progress Bar)

```css
.progress-bar {
  height: 8px;
  background: #2A2F38;
  border-radius: 4px;
  overflow: hidden;
}

.progress-bar-fill {
  height: 100%;
  background: linear-gradient(90deg, #4ECDC4, #45B7AA);
  border-radius: 4px;
  transition: width 0.3s ease;
}

/* 加载动画（ indeterminate ）*/
.progress-bar.indeterminate .progress-bar-fill {
  width: 30%;
  animation: indeterminate 1.5s infinite ease-in-out;
}

@keyframes indeterminate {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(400%); }
}
```

### 3.5 输入框 (Input)

```css
.input {
  background: #2A2F38;
  border: 1px solid #363C47;
  border-radius: 6px;
  padding: 8px 12px;
  font-family: 'Inter', sans-serif;
  font-size: 14px;
  color: #E8EAED;
  transition: border-color 0.2s ease;
}

.input:focus {
  outline: none;
  border-color: #4ECDC4;
}

.input::placeholder {
  color: #5C6370;
}

.input:disabled {
  background: #22262E;
  color: #5C6370;
  cursor: not-allowed;
}
```

### 3.6 下拉选择 (Select)

```css
.select {
  appearance: none;
  background: #2A2F38 url("data:image/svg+xml,...") no-repeat right 12px center;
  background-size: 12px;
  padding-right: 36px;
}
```

### 3.7 开关 (Toggle)

```css
.toggle {
  width: 40px;
  height: 22px;
  background: #363C47;
  border-radius: 11px;
  position: relative;
  cursor: pointer;
  transition: background 0.2s ease;
}

.toggle.active {
  background: #4ECDC4;
}

.toggle::after {
  content: '';
  position: absolute;
  width: 18px;
  height: 18px;
  background: #E8EAED;
  border-radius: 50%;
  top: 2px;
  left: 2px;
  transition: transform 0.2s ease;
}

.toggle.active::after {
  transform: translateX(18px);
}
```

### 3.8 表格 (Table)

```css
.table {
  width: 100%;
  border-collapse: collapse;
  font-family: 'Inter', sans-serif;
  font-size: 14px;
}

.table th {
  text-align: left;
  padding: 12px 16px;
  background: #1A1D23;
  color: #9AA0A9;
  font-weight: 500;
  border-bottom: 1px solid #363C47;
}

.table td {
  padding: 12px 16px;
  color: #E8EAED;
  border-bottom: 1px solid #363C47;
}

.table tr:hover td {
  background: rgba(78, 205, 196, 0.05);
}
```

---

## 4. 状态颜色规范

### 4.1 实验状态流

```
[未启动] --开始--> [运行中] --完成--> [完成]
                    |
                    +--出错--> [失败]
```

### 4.2 状态颜色定义

| 状态 | 颜色 | 使用场景 |
|------|------|----------|
| `idle` 未启动 | `#5C6370` | 状态徽章、进度条(未完成部分)、图标 |
| `running` 运行中 | `#4ECDC4` | 状态徽章、进度条填充、脉冲动画 |
| `completed` 完成 | `#7CB342` | 状态徽章、成功提示、指标达标 |
| `failed` 失败 | `#EF5350` | 状态徽章、错误提示、失败指标 |
| `warning` 警告 | `#FFA726` | 警告徽章、注意事项提示 |

### 4.3 图表配色方案

```css
/* 图表系列色板 */
.chart-colors {
  --series-1: #4ECDC4;  /* 冷青 */
  --series-2: #7CB342;  /* 冷绿 */
  --series-3: #FFA726;  /* 橙色 */
  --series-4: #AB47BC;  /* 紫罗兰（慎用） */
  --series-5: #42A5F5;  /* 天蓝 */
  --series-6: #78909C;  /* 灰蓝 */
}
```

---

## 5. 动效规范

### 5.1 过渡时间

| 动效类型 | 时长 |
|----------|------|
| 悬停状态 | `150ms` |
| 展开/折叠 | `200ms` |
| 进度更新 | `300ms` |
| 页面切换 | `250ms` |

### 5.2 动效曲线

```css
--ease-standard: cubic-bezier(0.4, 0, 0.2, 1);
--ease-decelerate: cubic-bezier(0, 0, 0.2, 1);
--ease-accelerate: cubic-bezier(0.4, 0, 1, 1);
```

### 5.3 状态动画

```css
/* 运行中状态 - 柔和脉冲 */
@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.6; }
}

/* 加载状态 - 旋转 */
@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
```

---

## 6. 设计原则总结

1. **克制用色**: 背景以深灰 `#22262E` 为主，少量冷青 `#4ECDC4` 作为强调
2. **等宽字体**: 标题和数据使用 JetBrains Mono，强化工程控制台感
3. **卡片化**: 所有内容区域使用卡片包裹，清晰分区
4. **状态明确**: 四色系统（灰/青/绿/红）覆盖所有状态场景
5. **微动效**: 仅在必要时使用动效（状态切换、进度更新），避免过度装饰
6. **工具感**: 强调功能性和可读性，而非视觉炫技
