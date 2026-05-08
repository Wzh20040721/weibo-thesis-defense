<template>
  <div class="cache-center">
    <div class="page-header mb-lg">
      <div class="flex items-center gap-lg">
        <div class="cache-summary">
          <span class="summary-label">总缓存大小</span>
          <span class="summary-value">{{ totalSize }}</span>
        </div>
        <div class="cache-summary">
          <span class="summary-label">缓存项</span>
          <span class="summary-value">{{ store.cacheItems.length }}</span>
        </div>
      </div>
      <div class="flex gap-md">
        <button class="btn btn-warning" @click="clearAllCache" :disabled="!store.cacheItems.length">
          清空全部
        </button>
      </div>
    </div>

    <div class="card">
      <div class="table-container">
        <table class="table">
          <thead>
            <tr>
              <th>缓存路径</th>
              <th>大小</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="item in store.cacheItems" :key="item.path">
              <td class="text-mono">{{ item.name || item.path }}</td>
              <td class="text-mono">{{ formatSize(item.size_mb) }}</td>
              <td>
                <button class="btn btn-icon" @click="viewCacheItem(item)" title="查看">◉</button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div v-if="!store.cacheItems.length && !store.loading" class="empty-state">
        <div class="empty-state-icon">◫</div>
        <div class="empty-state-title">暂无缓存</div>
        <div class="empty-state-text">缓存将在特征构建和模型训练时自动生成</div>
      </div>
    </div>

    <!-- Cache Item Modal -->
    <div v-if="showCacheModal" class="modal-overlay" @click.self="showCacheModal = false">
      <div class="modal">
        <div class="modal-header">
          <h3>缓存详情</h3>
          <button class="btn btn-icon" @click="showCacheModal = false">✕</button>
        </div>
        <div class="modal-body">
          <div class="cache-detail-grid">
            <div class="detail-item">
              <span class="detail-label">名称</span>
              <span class="detail-value text-mono">{{ selectedCacheItem?.name }}</span>
            </div>
            <div class="detail-item">
              <span class="detail-label">路径</span>
              <span class="detail-value text-mono">{{ selectedCacheItem?.path }}</span>
            </div>
            <div class="detail-item">
              <span class="detail-label">大小</span>
              <span class="detail-value">{{ formatSize(selectedCacheItem?.size_mb) }}</span>
            </div>
          </div>
        </div>
        <div class="modal-footer">
          <button class="btn btn-secondary" @click="showCacheModal = false">关闭</button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, getCurrentInstance } from 'vue'
import { useExperimentStore } from '../stores/experiment'

const store = useExperimentStore()
const { proxy } = getCurrentInstance()

onMounted(() => {
  store.fetchCache()
  
  if (proxy.$eventBus) {
    proxy.$eventBus.on('refresh', () => {
      store.fetchCache()
    })
  }
})

onUnmounted(() => {
  if (proxy.$eventBus) {
    proxy.$eventBus.events.refresh = []
  }
})


const showCacheModal = ref(false)
const selectedCacheItem = ref(null)

const totalSize = computed(() => {
  const total = store.cacheItems.reduce((acc, c) => acc + (c.size_mb || 0), 0)
  if (total < 1) return (total * 1024).toFixed(0) + ' KB'
  return total.toFixed(1) + ' MB'
})

const formatSize = (mb) => {
  if (!mb) return '-'
  if (mb < 1) return (mb * 1024).toFixed(0) + ' KB'
  return mb.toFixed(1) + ' MB'
}

const viewCacheItem = (item) => {
  selectedCacheItem.value = item
  showCacheModal.value = true
}

const clearAllCache = async () => {
  if (!confirm('确定要清空所有缓存吗？此操作不可恢复。')) return
  try {
    await store.clearCache()
  } catch (e) {
    console.error('Failed to clear cache:', e)
  }
}




</script>

<style scoped>
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: var(--spacing-xl);
  padding: var(--spacing-lg) 0;
}

.cache-summary {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.summary-label {
  font-size: 11px;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.summary-value {
  font-size: 24px;
  font-weight: 700;
  font-family: var(--font-mono);
  color: var(--text-primary);
}

.card {
  margin-top: var(--spacing-xl);
}

.btn-warning {
  background: var(--warning);
  color: var(--bg-primary);
  padding: 12px 20px;
  font-weight: 600;
}

.btn-warning:hover {
  background: #d9920a;
}

.cache-detail-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: var(--spacing-lg);
}

.detail-item {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.detail-label {
  font-size: 11px;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.detail-value {
  font-size: 14px;
  color: var(--text-primary);
  word-break: break-all;
}
</style>
