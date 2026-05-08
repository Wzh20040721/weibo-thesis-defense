<template>
  <div class="experiment-run">
    <div class="page-header mb-lg">
      <div class="flex items-center gap-md">
        <select v-model="statusFilter" class="form-input form-select" style="width: 150px;">
          <option value="">全部状态</option>
          <option value="running">运行中</option>
          <option value="completed">已完成</option>
          <option value="failed">失败</option>
        </select>
      </div>
      <button class="btn btn-primary" @click="showRunModal = true">
        + 新建实验
      </button>
    </div>

    <div class="card">
      <div class="table-container">
        <table class="table">
          <thead>
            <tr>
              <th>Run ID</th>
              <th>配置</th>
              <th>状态</th>
              <th>阶段</th>
              <th>耗时</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="run in filteredRuns" :key="run.run_id">
              <td class="text-mono">{{ run.run_id }}</td>
              <td>{{ run.config_name }}</td>
              <td>
                <span class="badge" :class="getStatusBadge(run.status)">
                  {{ getStatusText(run.status) }}
                </span>
              </td>
              <td class="text-muted">{{ run.current_phase || '-' }}</td>
              <td class="text-mono">{{ formatDuration(run.elapsed_seconds) }}</td>
              <td>
                <div class="flex gap-sm">
                  <button class="btn btn-icon" @click="viewLogs(run)" title="查看日志">☰</button>
                  <button v-if="run.status === 'running'" class="btn btn-icon" @click="viewStatus(run)" title="刷新状态">↻</button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div v-if="!filteredRuns.length && !store.loading" class="empty-state">
        <div class="empty-state-icon">▶</div>
        <div class="empty-state-title">暂无实验运行</div>
        <div class="empty-state-text">点击"新建实验"启动第一个实验</div>
      </div>
    </div>

    <!-- Logs Modal -->
    <div v-if="showLogsModal" class="modal-overlay" @click.self="closeLogsModal">
      <div class="modal modal-lg">
        <div class="modal-header">
          <h3>运行日志 - {{ selectedRun?.config_name }}</h3>
          <button class="btn btn-icon" @click="closeLogsModal">✕</button>
        </div>
        <div class="modal-body">
          <div class="log-viewer" ref="logViewer">
            <div v-for="(log, i) in runLogs" :key="i" class="log-entry" :class="getLogLevel(log)">
              <span class="log-time">{{ extractTime(log) }}</span>
              <span class="log-message">{{ log }}</span>
            </div>
            <div v-if="!runLogs.length" class="empty-state">
              <div class="empty-state-text">暂无日志</div>
            </div>
          </div>
        </div>
        <div class="modal-footer">
          <button class="btn btn-secondary" @click="refreshLogs">刷新</button>
          <button class="btn btn-primary" @click="closeLogsModal">关闭</button>
        </div>
      </div>
    </div>

    <!-- Run Modal -->
    <div v-if="showRunModal" class="modal-overlay" @click.self="showRunModal = false">
      <div class="modal">
        <div class="modal-header">
          <h3>启动新实验</h3>
          <button class="btn btn-icon" @click="showRunModal = false">✕</button>
        </div>
        <div class="modal-body">
          <div class="form-group">
            <label class="form-label">选择配置</label>
            <select v-model="newRun.configName" class="form-input form-select">
              <option v-for="cfg in store.configs" :key="cfg.name" :value="cfg.name">{{ cfg.name }}</option>
            </select>
          </div>
        </div>
        <div class="modal-footer">
          <button class="btn btn-secondary" @click="showRunModal = false">取消</button>
          <button class="btn btn-primary" @click="startRun" :disabled="!newRun.configName">启动</button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { useExperimentStore } from '../stores/experiment'

const store = useExperimentStore()

const statusFilter = ref('')
const showLogsModal = ref(false)
const showRunModal = ref(false)
const selectedRun = ref(null)
const runLogs = ref([])
const logViewer = ref(null)

const newRun = ref({
  configName: ''
})

let logPolling = null

const filteredRuns = computed(() => {
  if (!statusFilter.value) return store.runs
  return store.runs.filter(r => r.status === statusFilter.value)
})

const getStatusBadge = (status) => {
  const badges = {
    running: 'badge-warning',
    completed: 'badge-success',
    failed: 'badge-error'
  }
  return badges[status] || 'badge-default'
}

const getStatusText = (status) => {
  const texts = {
    running: '运行中',
    completed: '已完成',
    failed: '失败'
  }
  return texts[status] || status
}

const formatDuration = (seconds) => {
  if (!seconds) return '-'
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${mins}m ${secs}s`
}

const viewLogs = async (run) => {
  selectedRun.value = run
  showLogsModal.value = true
  await refreshLogs()
  startLogPolling()
}

const startLogPolling = () => {
  stopLogPolling()
  
  const pollLogs = () => {
    // 检查页面是否可见
    if (document.visibilityState === 'visible') {
      refreshLogs()
    }
  }
  
  // 立即执行一次
  pollLogs()
  
  // 设置轮询，每3秒检查一次
  logPolling = setInterval(pollLogs, 3000)
  
  // 监听页面可见性变化
  const handleVisibilityChange = () => {
    if (document.visibilityState === 'visible' && selectedRun.value) {
      // 页面重新可见时立即刷新一次
      refreshLogs()
    }
  }
  
  document.addEventListener('visibilitychange', handleVisibilityChange)
  
  // 保存事件监听器引用，以便在停止轮询时清理
  startLogPolling.visibilityChangeHandler = handleVisibilityChange
}

const stopLogPolling = () => {
  if (logPolling) {
    clearInterval(logPolling)
    logPolling = null
  }
  
  // 清理页面可见性变化的事件监听器
  if (startLogPolling.visibilityChangeHandler) {
    document.removeEventListener('visibilitychange', startLogPolling.visibilityChangeHandler)
    startLogPolling.visibilityChangeHandler = null
  }
}

const refreshLogs = async () => {
  if (!selectedRun.value) return
  try {
    const data = await store.getRunLogs(selectedRun.value.run_id)
    runLogs.value = data.logs || []
    // Scroll to bottom
    if (logViewer.value) {
      logViewer.value.scrollTop = logViewer.value.scrollHeight
    }
  } catch (e) {
    console.error('Failed to fetch logs:', e)
  }
}

const closeLogsModal = () => {
  stopLogPolling()
  showLogsModal.value = false
  selectedRun.value = null
  runLogs.value = []
}

const viewStatus = async (run) => {
  await store.getRunStatus(run.run_id)
  await store.fetchRuns()
}

const startRun = async () => {
  if (!newRun.value.configName) return
  try {
    await store.startRun(newRun.value.configName)
    showRunModal.value = false
    newRun.value.configName = ''
  } catch (e) {
    console.error('Failed to start run:', e)
  }
}

const extractTime = (log) => {
  const match = log.match(/^\[?(\d{2}:\d{2}:\d{2})\]?/)
  return match ? match[1] : ''
}

const getLogLevel = (log) => {
  if (log.includes('[ERROR]') || log.includes('ERROR:')) return 'error'
  if (log.includes('[WARN]') || log.includes('WARNING:')) return 'warning'
  if (log.includes('[SUCCESS]') || log.includes('completed')) return 'success'
  return 'info'
}

onMounted(() => {
  store.fetchRuns()
})

onUnmounted(() => {
  stopLogPolling()
})
</script>

<style scoped>
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: var(--spacing-xl);
  padding: var(--spacing-lg) 0;
}

.page-header .flex {
  gap: var(--spacing-lg);
}

.page-header .form-select {
  width: 180px;
  padding: 12px 16px;
}

.page-header .btn-primary {
  padding: 12px 24px;
}

.card {
  margin-top: var(--spacing-xl);
}

.modal-lg {
  max-width: 800px;
}

.modal-body {
  max-height: 500px;
  overflow-y: auto;
}

.log-viewer {
  max-height: 400px;
  overflow-y: auto;
}
</style>
