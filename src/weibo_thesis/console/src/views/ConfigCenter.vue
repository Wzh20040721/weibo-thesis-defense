<template>
  <div class="config-center">
    <div class="page-header mb-lg">
      <div class="flex items-center gap-md">
        <input
          v-model="searchQuery"
          type="text"
          class="form-input"
          placeholder="搜索配置..."
          style="max-width: 300px;"
        />
      </div>
      <button class="btn btn-primary" @click="showNewConfigModal = true">
        + 新建配置
      </button>
    </div>

    <div class="config-grid" v-if="paginatedConfigs.length">
      <div v-for="config in paginatedConfigs" :key="config.name" class="config-card" @click="viewConfig(config.name)">
        <div class="config-card-header">
          <span class="config-card-name text-mono">{{ config.name }}</span>
          <span class="badge badge-info">{{ config.model || 'xgboost' }}</span>
        </div>
        <div class="config-card-desc text-muted">
          {{ config.description || '无描述' }}
        </div>
        <div class="config-card-meta">
          <span class="meta-item">
            <span class="meta-icon">⚙</span>
            {{ config.features || 0 }} 特征
          </span>
          <span class="meta-item">
            <span class="meta-icon">◉</span>
            {{ config.status || '就绪' }}
          </span>
        </div>
        <div class="config-card-actions">
          <button class="btn btn-success" @click.stop="runConfig(config.name)" :disabled="isRunning(config.name)">
            {{ isRunning(config.name) ? '运行中' : '启动实验' }}
          </button>
          <button class="btn btn-secondary" @click.stop="editConfig(config.name)">编辑</button>
          <button class="btn btn-icon" @click.stop="duplicateConfig(config)">⎘</button>
        </div>
      </div>
    </div>

    <!-- Pagination -->
    <div v-if="paginatedConfigs.length" class="pagination-container">
      <div class="pagination-info">
        显示 {{ (store.pagination.configs.page - 1) * store.pagination.configs.pageSize + 1 }} - {{ Math.min(store.pagination.configs.page * store.pagination.configs.pageSize, store.pagination.configs.total) }} 共 {{ store.pagination.configs.total }} 条
      </div>
      <div class="pagination-controls">
        <button class="btn btn-sm" @click="handlePageChange(store.pagination.configs.page - 1)" :disabled="store.pagination.configs.page === 1">
          上一页
        </button>
        <span class="page-info">
          {{ store.pagination.configs.page }} / {{ Math.ceil(store.pagination.configs.total / store.pagination.configs.pageSize) }}
        </span>
        <button class="btn btn-sm" @click="handlePageChange(store.pagination.configs.page + 1)" :disabled="store.pagination.configs.page >= Math.ceil(store.pagination.configs.total / store.pagination.configs.pageSize)">
          下一页
        </button>
      </div>
    </div>

    <div v-else-if="store.loading" class="loading">
      <div class="spinner"></div>
    </div>

    <div v-else class="empty-state">
      <div class="empty-state-icon">⚙</div>
      <div class="empty-state-title">暂无配置</div>
      <div class="empty-state-text">点击"新建配置"创建第一个实验配置</div>
    </div>

    <!-- New Config Modal -->
    <div v-if="showNewConfigModal" class="modal-overlay" @click.self="showNewConfigModal = false">
      <div class="modal">
        <div class="modal-header">
          <h3>新建配置</h3>
          <button class="btn btn-icon" @click="showNewConfigModal = false">✕</button>
        </div>
        <div class="modal-body">
          <div class="form-group">
            <label class="form-label">配置名称</label>
            <input v-model="newConfig.name" type="text" class="form-input" placeholder="my_experiment_v1" />
          </div>
          <div class="form-group">
            <label class="form-label">描述</label>
            <input v-model="newConfig.description" type="text" class="form-input" placeholder="实验描述" />
          </div>
          <div class="form-group">
            <label class="form-label">基础配置</label>
            <select v-model="newConfig.template" class="form-input form-select">
              <option value="">空白配置</option>
              <option v-for="cfg in store.configs" :key="cfg.name" :value="cfg.name">{{ cfg.name }}</option>
            </select>
          </div>
        </div>
        <div class="modal-footer">
          <button class="btn btn-secondary" @click="showNewConfigModal = false">取消</button>
          <button class="btn btn-primary" @click="createConfig">创建并编辑</button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, getCurrentInstance } from 'vue'
import { useRouter } from 'vue-router'
import { useExperimentStore } from '../stores/experiment'

const router = useRouter()
const store = useExperimentStore()
const { proxy } = getCurrentInstance()

onMounted(() => {
  store.fetchConfigs()
  
  if (proxy.$eventBus) {
    proxy.$eventBus.on('refresh', () => {
      store.fetchConfigs()
    })
  }
})

onUnmounted(() => {
  if (proxy.$eventBus) {
    proxy.$eventBus.events.refresh = []
  }
})


const searchQuery = ref('')
const showNewConfigModal = ref(false)
const newConfig = ref({
  name: '',
  description: '',
  template: ''
})

const filteredConfigs = computed(() => {
  if (!searchQuery.value) return store.configs
  const query = searchQuery.value.toLowerCase()
  return store.configs.filter(c =>
    c.name.toLowerCase().includes(query) ||
    c.description?.toLowerCase().includes(query)
  )
})

const paginatedConfigs = computed(() => {
  return store.getPaginatedConfigs()
})

const pageSize = ref(10)

const handlePageChange = (page) => {
  store.setConfigPage(page)
}

const handlePageSizeChange = (size) => {
  store.setConfigPageSize(size)
  pageSize.value = size
}

const isRunning = (name) => store.runningExperiments.has(name)

const viewConfig = (name) => {
  router.push(`/configs/${name}`)
}

const editConfig = (name) => {
  router.push(`/configs/${name}?edit=true`)
}

const duplicateConfig = (config) => {
  newConfig.value = {
    name: config.name + '_copy',
    description: config.description || '',
    template: config.name
  }
  showNewConfigModal.value = true
}

const createConfig = () => {
  if (!newConfig.value.name) return
  router.push(`/configs/${newConfig.value.name}?edit=true&template=${newConfig.value.template}`)
  showNewConfigModal.value = false
}

const runConfig = async (name) => {
  try {
    await store.startRun(name)
    proxy.$toast.success('实验启动成功!')
  } catch (e) {
    console.error('Failed to run:', e)
    proxy.$toast.error(`启动失败: ${e.message || '未知错误'}`)
  }
}

onMounted(() => {
  store.fetchConfigs()
})
</script>

<style scoped>
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: var(--spacing-lg) 0;
  margin-bottom: var(--spacing-xl);
}

.page-header .form-input {
  padding: 12px 16px;
  min-width: 300px;
}

.page-header .btn-primary {
  padding: 12px 24px;
}

.config-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
  gap: var(--spacing-xl);
  margin-top: var(--spacing-xl);
}

.config-card {
  background: var(--bg-card);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-lg);
  padding: var(--spacing-xl);
  cursor: pointer;
  transition: all var(--transition-normal);
}

.config-card:hover {
  border-color: var(--accent-mint);
  box-shadow: var(--shadow-lg);
}

.config-card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: var(--spacing-md);
}

.config-card-name {
  font-size: 16px;
  font-weight: 600;
  color: var(--text-primary);
}

.config-card-desc {
  font-size: 13px;
  margin-bottom: var(--spacing-md);
  line-height: 1.5;
}

.config-card-meta {
  display: flex;
  gap: var(--spacing-lg);
  margin-bottom: var(--spacing-lg);
  padding-bottom: var(--spacing-md);
  border-bottom: 1px solid var(--border-subtle);
}

.meta-item {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  font-size: 12px;
  color: var(--text-muted);
}

.meta-icon {
  color: var(--accent-mint);
}

.config-card-actions {
  display: flex;
  gap: var(--spacing-md);
}

/* Modal */
.modal-overlay {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(0, 0, 0, 0.7);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
}

.modal {
  background: var(--bg-card);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-lg);
  width: 100%;
  max-width: 480px;
  box-shadow: var(--shadow-lg);
}

.modal-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: var(--spacing-lg);
  border-bottom: 1px solid var(--border-color);
}

.modal-header h3 {
  font-size: 16px;
  font-weight: 600;
}

.modal-body {
  padding: var(--spacing-lg);
}

.modal-footer {
  display: flex;
  justify-content: flex-end;
  gap: var(--spacing-md);
  padding: var(--spacing-lg);
  border-top: 1px solid var(--border-color);
}

/* Pagination */
.pagination-container {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: var(--spacing-xl);
  padding-top: var(--spacing-lg);
  border-top: 1px solid var(--border-color);
}

.pagination-info {
  font-size: 13px;
  color: var(--text-muted);
}

.pagination-controls {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
}

.page-info {
  font-size: 14px;
  color: var(--text-primary);
  min-width: 80px;
  text-align: center;
}

.btn-sm {
  padding: 6px 12px;
  font-size: 12px;
  border-radius: var(--radius-sm);
}
</style>
