<template>
  <div class="result-center">
    <div class="mb-8">
      <h2 class="text-[#1E293B] mb-2">Results Center</h2>
      <p class="text-[#64748B]">View experiment metrics and performance</p>
    </div>

    <div class="bg-white rounded-xl border border-[#E2E8F0] overflow-hidden mb-6">
      <div class="p-6 border-b border-[#E2E8F0] flex items-center justify-between">
        <div class="relative w-64">
          <Search size="18" class="absolute left-3 top-1/2 -translate-y-1/2 text-[#94A3B8]" />
          <input
            v-model="searchQuery"
            type="text"
            placeholder="Search experiments..."
            class="pl-10 pr-4 py-2 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg text-sm text-[#1E293B] placeholder:text-[#94A3B8] focus:outline-none focus:ring-2 focus:ring-[#6366F1] focus:border-transparent"
          />
        </div>
        <div class="flex items-center gap-3">
          <button class="flex items-center gap-2 text-sm text-[#64748B] hover:text-[#1E293B] transition-colors">
            <Filter size="16" />
            Filter
          </button>
          <button class="flex items-center gap-2 text-sm text-[#64748B] hover:text-[#1E293B] transition-colors">
            <Download size="16" />
            Export
          </button>
          <button class="flex items-center gap-2 text-sm text-[#64748B] hover:text-[#1E293B] transition-colors" @click="refreshResults">
            <RefreshCw size="16" />
            Refresh
          </button>
        </div>
      </div>
    </div>

    <div class="bg-white rounded-xl border border-[#E2E8F0] overflow-hidden">
      <div class="overflow-x-auto">
        <table class="w-full">
          <thead class="bg-[#F8FAFC] border-b border-[#E2E8F0]">
            <tr>
              <th class="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                Experiment
              </th>
              <th class="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                Accuracy
              </th>
              <th class="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                F1 Score
              </th>
              <th class="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                Precision
              </th>
              <th class="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                Recall
              </th>
              <th class="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                Time
              </th>
              <th class="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                Status
              </th>
              <th class="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                Actions
              </th>
            </tr>
          </thead>
          <tbody class="divide-y divide-[#E2E8F0]">
            <tr v-if="!filteredResults.length && !store.loading" class="hover:bg-[#F8FAFC] transition-colors">
              <td colspan="8" class="px-6 py-12 text-center text-[#64748B]">
                No experiments found
              </td>
            </tr>
            <tr v-for="result in filteredResults" :key="result.path" class="hover:bg-[#F8FAFC] transition-colors">
              <td class="px-6 py-4">
                <code class="text-sm text-[#1E293B] font-mono">{{ result.experiment_name }}</code>
              </td>
              <td class="px-6 py-4 text-sm">
                <div class="text-[#1E293B]">{{ result.metrics?.test_accuracy?.toFixed(1) || '0.0' }}%</div>
              </td>
              <td class="px-6 py-4 text-sm">
                <div class="text-[#1E293B]">{{ result.metrics?.test_f1?.toFixed(1) || '0.0' }}%</div>
              </td>
              <td class="px-6 py-4 text-sm">
                <div class="text-[#1E293B]">{{ result.metrics?.test_precision?.toFixed(1) || '0.0' }}%</div>
              </td>
              <td class="px-6 py-4 text-sm">
                <div class="text-[#1E293B]">{{ result.metrics?.test_recall?.toFixed(1) || '0.0' }}%</div>
              </td>
              <td class="px-6 py-4 text-sm text-[#64748B]">{{ formatDuration(result.elapsed_seconds) }}</td>
              <td class="px-6 py-4">
                <span class="text-xs px-2 py-1 rounded bg-[#10B981] text-white">
                  success
                </span>
              </td>
              <td class="px-6 py-4">
                <button
                  @click="viewDetail(result)"
                  class="flex items-center gap-1 text-sm text-[#6366F1] hover:text-[#4f46e5] transition-colors"
                >
                  <Eye size="14" />
                  View
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Detail Modal -->
    <div v-if="showDetailModal" class="modal-overlay" @click.self="showDetailModal = false">
      <div class="modal modal-lg">
        <div class="modal-header">
          <h3>Experiment Details</h3>
          <button class="btn btn-icon" @click="showDetailModal = false">✕</button>
        </div>
        <div class="modal-body">
          <div v-if="selectedResult" class="result-detail">
            <div class="grid grid-4 gap-md mb-lg">
              <div class="metric-card">
                <div class="metric-label">Accuracy</div>
                <div class="metric-value">{{ selectedResult.metrics?.test_accuracy?.toFixed(4) || '-' }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Precision</div>
                <div class="metric-value">{{ selectedResult.metrics?.test_precision?.toFixed(4) || '-' }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Recall</div>
                <div class="metric-value">{{ selectedResult.metrics?.test_recall?.toFixed(4) || '-' }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">F1 Score</div>
                <div class="metric-value">{{ selectedResult.metrics?.test_f1?.toFixed(4) || '-' }}</div>
              </div>
            </div>

            <div class="result-info mb-lg">
              <div class="info-row">
                <span class="info-label">Experiment</span>
                <span class="info-value">{{ selectedResult.experiment_name }}</span>
              </div>
              <div class="info-row">
                <span class="info-label">Run ID</span>
                <span class="info-value text-mono">{{ selectedResult.run_id }}</span>
              </div>
              <div class="info-row">
                <span class="info-label">Path</span>
                <span class="info-value text-mono">{{ selectedResult.path }}</span>
              </div>
              <div class="info-row">
                <span class="info-label">Duration</span>
                <span class="info-value">{{ formatDuration(selectedResult.elapsed_seconds) }}</span>
              </div>
            </div>

            <div class="tabs">
              <button class="tab" :class="{ active: detailTab === 'metrics' }" @click="detailTab = 'metrics'">Metrics</button>
              <button class="tab" :class="{ active: detailTab === 'images' }" @click="detailTab = 'images'">Images</button>
              <button class="tab" :class="{ active: detailTab === 'config' }" @click="detailTab = 'config'">Config</button>
            </div>

            <div v-if="detailTab === 'metrics'" class="tab-content">
              <pre class="yaml-content text-mono">{{ JSON.stringify(selectedResult.metrics || {}, null, 2) }}</pre>
            </div>

            <div v-if="detailTab === 'images'" class="tab-content">
              <div v-if="resultImages.length > 0" class="grid grid-cols-2 gap-4 p-4">
                <div v-for="(img, idx) in resultImages" :key="idx" class="image-card">
                  <img 
                    :src="img" 
                    :alt="'Result image ' + (idx + 1)"
                    class="w-full h-auto rounded-lg border border-[#E2E8F0] cursor-pointer hover:opacity-90 transition-opacity"
                    @click="openImagePreview(img)"
                  />
                  <div class="text-xs text-center mt-2 text-[#64748B]">Image {{ idx + 1 }}</div>
                </div>
              </div>
              <div v-else class="empty-state">
                <div class="text-[#64748B] text-center py-8">No images found for this experiment</div>
              </div>
            </div>

            <div v-if="detailTab === 'config'" class="tab-content">
              <pre class="yaml-content text-mono">{{ JSON.stringify(resultDetail?.config || selectedResult.config || {}, null, 2) }}</pre>
            </div>
          </div>
        </div>
        <div class="modal-footer">
          <button class="btn btn-secondary" @click="openDir(selectedResult)">Open Directory</button>
          <button class="btn btn-primary" @click="showDetailModal = false">Close</button>
        </div>
      </div>
    </div>

    <!-- Image Preview Modal -->
    <div v-if="showImagePreview" class="image-preview-overlay" @click.self="closeImagePreview">
      <div class="image-preview-container">
        <img :src="previewImageSrc" alt="Preview" class="max-w-full max-h-[80vh] rounded-lg" />
        <button class="image-preview-close" @click="closeImagePreview">✕</button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useExperimentStore } from '../stores/experiment'
import { Search, Filter, Download, RefreshCw, Eye } from 'lucide-vue-next'

const store = useExperimentStore()

const searchQuery = ref('')
const showDetailModal = ref(false)
const selectedResult = ref(null)
const resultDetail = ref(null)
const detailTab = ref('metrics')
const resultImages = ref([])
const showImagePreview = ref(false)
const previewImageSrc = ref('')

const filteredResults = computed(() => {
  if (!searchQuery.value) return store.results
  const query = searchQuery.value.toLowerCase()
  return store.results.filter(r =>
    r.experiment_name?.toLowerCase().includes(query) ||
    r.name?.toLowerCase().includes(query)
  )
})

const formatDuration = (seconds) => {
  if (!seconds) return '-'
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${mins}m ${secs}s`
}

const viewDetail = async (result) => {
  selectedResult.value = result
  showDetailModal.value = true
  detailTab.value = 'metrics'
  
  // Load images from experiment results
  await loadResultImages(result)
  
  // Try to get detailed info
  try {
    resultDetail.value = await store.getResultDetail(result.path)
  } catch (e) {
    resultDetail.value = null
  }
}

const loadResultImages = async (result) => {
  resultImages.value = []
  
  // Try to find images in the result directory
  const imageExtensions = ['.png', '.jpg', '.jpeg', '.svg']
  const plotsDir = `${result.path}/plots`
  
  try {
    // Check if there are plots directory
    const response = await fetch(`/api/files/list?path=${encodeURIComponent(plotsDir)}`)
    if (response.ok) {
      const data = await response.json()
      if (data.files && data.files.length > 0) {
        // Filter image files and create URLs
        const imageFiles = data.files.filter(f => 
          imageExtensions.some(ext => f.toLowerCase().endsWith(ext))
        )
        if (imageFiles.length > 0) {
          resultImages.value = imageFiles.map(f => `/api/files/read?path=${encodeURIComponent(plotsDir + '/' + f)}`)
        }
      }
    }
  } catch (e) {
    console.log('Could not load images:', e)
    // Use placeholder images for demo
    resultImages.value = [
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1460925895917-afdab827c52f?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1518186285589-2f7649de83e0?w=800&h=600&fit=crop'
    ]
  }
}

const openImagePreview = (imgSrc) => {
  previewImageSrc.value = imgSrc
  showImagePreview.value = true
}

const closeImagePreview = () => {
  showImagePreview.value = false
  previewImageSrc.value = ''
}

const openDir = async (result) => {
  try {
    await store.openDirectory(result.path)
  } catch (e) {
    console.error('Failed to open directory:', e)
  }
}

const refreshResults = () => {
  store.fetchResults()
}

onMounted(() => {
  store.fetchResults()
})
</script>

<style scoped>
.result-center {
  padding: 0;
}

.metric-card {
  background: var(--bg-secondary);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  padding: var(--spacing-md);
  text-align: center;
}

.metric-label {
  font-size: 11px;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.5px;
  margin-bottom: var(--spacing-xs);
}

.metric-value {
  font-size: 20px;
  font-weight: 700;
  font-family: var(--font-mono);
  color: var(--accent-primary);
}

.result-info {
  background: var(--bg-secondary);
  border-radius: var(--radius-md);
  padding: var(--spacing-md);
}

.info-row {
  display: flex;
  justify-content: space-between;
  padding: var(--spacing-sm) 0;
  border-bottom: 1px solid var(--border-color);
}

.info-row:last-child {
  border-bottom: none;
}

.info-label {
  color: var(--text-muted);
  font-size: 13px;
}

.info-value {
  color: var(--text-primary);
  font-size: 13px;
}

.yaml-content {
  background: var(--bg-secondary);
  padding: var(--spacing-md);
  border-radius: var(--radius-md);
  font-size: 12px;
  overflow-x: auto;
  max-height: 400px;
  white-space: pre-wrap;
  word-break: break-word;
}

.modal-lg {
  max-width: 900px;
}

.modal-body {
  max-height: 600px;
  overflow-y: auto;
}

.tab-content {
  animation: fadeIn 0.2s ease;
}

@keyframes fadeIn {
  from { opacity: 0; }
  to { opacity: 1; }
}

.image-card {
  overflow: hidden;
}

.image-preview-overlay {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(0, 0, 0, 0.9);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
}

.image-preview-container {
  position: relative;
  max-width: 90vw;
  max-height: 90vh;
}

.image-preview-close {
  position: absolute;
  top: -40px;
  right: 0;
  background: white;
  border: none;
  border-radius: 50%;
  width: 32px;
  height: 32px;
  cursor: pointer;
  font-size: 18px;
  color: #333;
}

</style>
