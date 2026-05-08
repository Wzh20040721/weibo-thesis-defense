<template>
  <div class="dashboard">
    <div class="mb-8">
      <h2 class="text-[#1E293B] mb-2">Dashboard Overview</h2>
      <p class="text-[#64748B]">Monitor your ML experiments at a glance</p>
    </div>

    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
      <div class="bg-white rounded-xl p-6 border border-[#E2E8F0] hover:shadow-lg transition-all cursor-pointer hover:-translate-y-1">
        <div class="flex items-center justify-between mb-4">
          <div class="p-3 rounded-lg bg-[#6366F1]">
            <Settings size="24" class="text-white" />
          </div>
        </div>
        <div class="text-3xl text-[#1E293B] mb-1">{{ store.configs.length }}</div>
        <div class="text-sm text-[#64748B]">Available Configs</div>
      </div>
      <div class="bg-white rounded-xl p-6 border border-[#E2E8F0] hover:shadow-lg transition-all cursor-pointer hover:-translate-y-1">
        <div class="flex items-center justify-between mb-4">
          <div class="p-3 rounded-lg bg-[#10B981]">
            <Play size="24" class="text-white" />
          </div>
        </div>
        <div class="text-3xl text-[#1E293B] mb-1">{{ runningCount }}</div>
        <div class="text-sm text-[#64748B]">Running Tasks</div>
      </div>
      <div class="bg-white rounded-xl p-6 border border-[#E2E8F0] hover:shadow-lg transition-all cursor-pointer hover:-translate-y-1">
        <div class="flex items-center justify-between mb-4">
          <div class="p-3 rounded-lg bg-[#8B5CF6]">
            <FileText size="24" class="text-white" />
          </div>
        </div>
        <div class="text-3xl text-[#1E293B] mb-1">{{ store.results.length }}</div>
        <div class="text-sm text-[#64748B]">Total Experiments</div>
      </div>
      <div class="bg-white rounded-xl p-6 border border-[#E2E8F0] hover:shadow-lg transition-all cursor-pointer hover:-translate-y-1">
        <div class="flex items-center justify-between mb-4">
          <div class="p-3 rounded-lg bg-[#F59E0B]">
            <Database size="24" class="text-white" />
          </div>
        </div>
        <div class="text-3xl text-[#1E293B] mb-1">{{ cacheSize }}</div>
        <div class="text-sm text-[#64748B]">Cache Size</div>
      </div>
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
      <!-- Recent Experiments -->
      <div class="lg:col-span-2">
        <div class="bg-white rounded-xl border border-[#E2E8F0] overflow-hidden">
          <div class="p-6 border-b border-[#E2E8F0] flex items-center justify-between">
            <h3 class="text-[#1E293B]">Recent Experiments</h3>
            <router-link to="/results" class="text-sm text-[#6366F1] hover:underline">
              View All
            </router-link>
          </div>
          <div class="p-6">
            <div v-if="store.recentResults.length">
              <div 
                v-for="result in store.recentResults.slice(0, 5)" 
                :key="result.path"
                class="flex items-center justify-between py-3 border-b border-[#E2E8F0] hover:bg-[#F8FAFC] p-3 -mx-3 rounded-lg transition-colors"
              >
                <div>
                  <div class="text-[#1E293B] font-medium">{{ result.experiment_name }}</div>
                  <div class="text-xs text-[#64748B]">{{ formatDuration(result.elapsed_seconds) }}</div>
                </div>
                <div class="flex items-center gap-4">
                  <div class="text-sm text-[#1E293B]">{{ result.metrics?.test_accuracy?.toFixed(1) || '0.0' }}% accuracy</div>
                  <span class="text-xs px-2 py-1 rounded bg-[#10B981] text-white">
                    success
                  </span>
                </div>
              </div>
            </div>
            <div v-else class="empty-state">
              <div class="empty-state-icon"><BarChart2 /></div>
              <div class="empty-state-title">No experiments found</div>
              <div class="empty-state-text">Run an experiment to see results</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Quick Actions -->
      <div>
        <div class="bg-white rounded-xl border border-[#E2E8F0] overflow-hidden">
          <div class="p-6 border-b border-[#E2E8F0]">
            <h3 class="text-[#1E293B]">Quick Actions</h3>
          </div>
          <div class="p-6 grid grid-cols-2 gap-4">
            <router-link to="/configs" class="flex flex-col items-center justify-center p-4 bg-[#F8FAFC] rounded-lg hover:bg-[#E2E8F0] transition-colors cursor-pointer">
              <div class="p-3 bg-[#6366F1] bg-opacity-10 rounded-lg mb-2">
                <Settings size="20" class="text-[#6366F1]" />
              </div>
              <div class="text-sm font-medium text-[#1E293B]">New Config</div>
            </router-link>
            <router-link to="/experiments" class="flex flex-col items-center justify-center p-4 bg-[#F8FAFC] rounded-lg hover:bg-[#E2E8F0] transition-colors cursor-pointer">
              <div class="p-3 bg-[#10B981] bg-opacity-10 rounded-lg mb-2">
                <Play size="20" class="text-[#10B981]" />
              </div>
              <div class="text-sm font-medium text-[#1E293B]">Start Experiment</div>
            </router-link>
            <router-link to="/results" class="flex flex-col items-center justify-center p-4 bg-[#F8FAFC] rounded-lg hover:bg-[#E2E8F0] transition-colors cursor-pointer">
              <div class="p-3 bg-[#8B5CF6] bg-opacity-10 rounded-lg mb-2">
                <Eye size="20" class="text-[#8B5CF6]" />
              </div>
              <div class="text-sm font-medium text-[#1E293B]">View Results</div>
            </router-link>
            <router-link to="/cache" class="flex flex-col items-center justify-center p-4 bg-[#F8FAFC] rounded-lg hover:bg-[#E2E8F0] transition-colors cursor-pointer">
              <div class="p-3 bg-[#F59E0B] bg-opacity-10 rounded-lg mb-2">
                <Database size="20" class="text-[#F59E0B]" />
              </div>
              <div class="text-sm font-medium text-[#1E293B]">Manage Cache</div>
            </router-link>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, onMounted, onUnmounted, getCurrentInstance } from 'vue'
import { useExperimentStore } from '../stores/experiment'
import { Settings, Play, FileText, Database, Eye, BarChart2 } from 'lucide-vue-next'

const store = useExperimentStore()
const { proxy } = getCurrentInstance()

const refreshAllData = async () => {
  await Promise.all([
    store.fetchConfigs(),
    store.fetchRuns(),
    store.fetchResults(),
    store.fetchCache()
  ])
}

onMounted(async () => {
  await refreshAllData()
  
  if (proxy.$eventBus) {
    proxy.$eventBus.on('refresh', refreshAllData)
  }
})

onUnmounted(() => {
  if (proxy.$eventBus) {
    // 清理事件监听器
    proxy.$eventBus.events.refresh = []
  }
})

const runningCount = computed(() => store.activeRuns.length)

const cacheSize = computed(() => {
  const total = store.cacheItems.reduce((acc, c) => acc + (c.size_mb || 0), 0)
  return total.toFixed(1) + ' MB'
})

const formatDuration = (seconds) => {
  if (!seconds) return '-'
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${mins}m ${secs}s`
}
</script>

<style scoped>
.dashboard {
  padding: 0;
}

.empty-state {
  text-align: center;
  padding: 2rem 1rem;
  color: var(--text-muted);
}

.empty-state-icon {
  font-size: 3rem;
  margin-bottom: 1rem;
  opacity: 0.5;
}

.empty-state-title {
  font-size: 1rem;
  font-weight: 600;
  color: var(--text-secondary);
  margin-bottom: 0.5rem;
}

.empty-state-text {
  font-size: 0.875rem;
  color: var(--text-muted);
}
</style>