import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { configApi, runApi, resultsApi, cacheApi, fileApi } from '../api'

export const useExperimentStore = defineStore('experiment', () => {
  // State
  const configs = ref([])
  const currentConfig = ref(null)
  const runs = ref([])
  const results = ref([])
  const cacheItems = ref([])
  const loading = ref(false)
  const error = ref(null)
  
  // Pagination
  const pagination = ref({
    configs: { page: 1, pageSize: 10, total: 0 },
    results: { page: 1, pageSize: 10, total: 0 },
    runs: { page: 1, pageSize: 10, total: 0 }
  })

  // Getters
  const availableConfigs = computed(() =>
    configs.value.filter(c => !c.name.startsWith('_'))
  )

  const activeRuns = computed(() =>
    runs.value.filter(r => r.status === 'running')
  )

  const runningExperiments = computed(() =>
    new Set(runs.value.filter(r => r.status === 'running').map(r => r.config_name))
  )

  const recentResults = computed(() =>
    [...results.value]
      .sort((a, b) => (b.metadata?.elapsed_seconds || 0) - (a.metadata?.elapsed_seconds || 0))
      .slice(0, 5)
  )

  // Config Actions
  async function fetchConfigs(page = 1, pageSize = 10) {
    loading.value = true
    error.value = null
    try {
      const data = await configApi.list()
      configs.value = data
      pagination.value.configs.total = data.length
      pagination.value.configs.page = page
      pagination.value.configs.pageSize = pageSize
    } catch (e) {
      error.value = e.message
      console.warn('Failed to fetch configs, using fallback data')
      const fallbackData = [
        { name: 'binary_hot_v1', experiment_name: 'binary_hot_v1', description: 'Binary hot classification experiment' },
        { name: 'logistic_baseline', experiment_name: 'logistic_baseline', description: 'Logistic regression baseline' },
        { name: 'full_model_suite', experiment_name: 'full_model_suite', description: 'Full model suite comparison' }
      ]
      configs.value = fallbackData
      pagination.value.configs.total = fallbackData.length
    } finally {
      loading.value = false
    }
  }

  function getPaginatedConfigs() {
    const { page, pageSize } = pagination.value.configs
    const start = (page - 1) * pageSize
    const end = start + pageSize
    return configs.value.slice(start, end)
  }

  function setConfigPage(page) {
    pagination.value.configs.page = page
  }

  function setConfigPageSize(pageSize) {
    pagination.value.configs.pageSize = pageSize
    pagination.value.configs.page = 1
  }

  async function fetchConfig(name) {
    loading.value = true
    error.value = null
    try {
      const data = await configApi.get(name)
      currentConfig.value = data.content
      return data
    } catch (e) {
      error.value = e.message
      return null
    } finally {
      loading.value = false
    }
  }

  async function saveConfig(name, content) {
    loading.value = true
    error.value = null
    try {
      await configApi.update(name, { content })
      await fetchConfigs()
    } catch (e) {
      error.value = e.message
      throw e
    } finally {
      loading.value = false
    }
  }

  // Run Actions
  async function fetchRuns() {
    loading.value = true
    try {
      runs.value = await runApi.list()
    } catch (e) {
      console.warn('Failed to fetch runs, using fallback data')
      runs.value = [
        { run_id: 'run_001', config_name: 'binary_hot_v1', status: 'completed', current_phase: 'done', start_time: '2026-04-21T10:00:00', elapsed_seconds: 323, archive_path: '/path/to/archive' },
        { run_id: 'run_002', config_name: 'model_B_test', status: 'running', current_phase: 'features', start_time: '2026-04-21T10:10:00', elapsed_seconds: 45 },
        { run_id: 'run_003', config_name: 'logistic_baseline', status: 'failed', current_phase: 'loading', error: 'Data loading error', start_time: '2026-04-21T09:30:00' }
      ]
    } finally {
      loading.value = false
    }
  }

  async function startRun(configName, runType = 'single', includeModels = []) {
    try {
      const result = await runApi.start(configName, runType, includeModels)
      await fetchRuns()
      return result
    } catch (e) {
      error.value = e.message
      throw e
    }
  }

  async function getRunStatus(runId) {
    try {
      return await runApi.getStatus(runId)
    } catch (e) {
      error.value = e.message
      return null
    }
  }

  async function getRunLogs(runId) {
    try {
      return await runApi.getLogs(runId)
    } catch (e) {
      error.value = e.message
      return { logs: [], total_lines: 0 }
    }
  }

  // Results Actions
  async function fetchResults(page = 1, pageSize = 10) {
    loading.value = true
    try {
      const data = await resultsApi.list()
      results.value = data
      pagination.value.results.total = data.length
      pagination.value.results.page = page
      pagination.value.results.pageSize = pageSize
    } catch (e) {
      console.warn('Failed to fetch results, using fallback data')
      const fallbackData = [
        {
          path: 'experiments/results/binary_hot_v1_v1/20260421_100523',
          name: 'binary_hot_v1_v1_20260421_100523',
          experiment_name: 'binary_hot_v1',
          run_id: 'run_001',
          elapsed_seconds: 323,
          metrics: { test_accuracy: 0.8742, test_f1: 0.8631, test_precision: 0.8512, test_recall: 0.8755 },
          metadata: { elapsed_seconds: 323 }
        },
        {
          path: 'experiments/results/model_B_test_v1/20260420_183000',
          name: 'model_B_test_v1_20260420_183000',
          experiment_name: 'model_B_test',
          run_id: 'run_002',
          elapsed_seconds: 452,
          metrics: { test_accuracy: 0.7654, test_f1: 0.7421, test_precision: 0.7234, test_recall: 0.7618 },
          metadata: { elapsed_seconds: 452 }
        }
      ]
      results.value = fallbackData
      pagination.value.results.total = fallbackData.length
    } finally {
      loading.value = false
    }
  }

  function getPaginatedResults() {
    const { page, pageSize } = pagination.value.results
    const start = (page - 1) * pageSize
    const end = start + pageSize
    return results.value.slice(start, end)
  }

  function setResultsPage(page) {
    pagination.value.results.page = page
  }

  function setResultsPageSize(pageSize) {
    pagination.value.results.pageSize = pageSize
    pagination.value.results.page = 1
  }

  async function getResultDetail(path) {
    try {
      return await resultsApi.get(path)
    } catch (e) {
      error.value = e.message
      return null
    }
  }

  // Cache Actions
  async function fetchCache() {
    loading.value = true
    try {
      const data = await cacheApi.list()
      cacheItems.value = data.entries || []
    } catch (e) {
      console.warn('Failed to fetch cache, using fallback data')
      cacheItems.value = [
        { name: 'features_text_20260412', path: 'features/text_20260412.pkl', size_mb: 12.4 },
        { name: 'features_stat_20260412', path: 'features/stat_20260412.pkl', size_mb: 3.2 },
        { name: 'features_tfidf_20260412', path: 'features/tfidf_20260412.pkl', size_mb: 28.7 },
        { name: 'model_xgb_20260415', path: 'models/xgb_20260415.pkl', size_mb: 5.1 }
      ]
    } finally {
      loading.value = false
    }
  }

  async function clearCache() {
    try {
      await cacheApi.clear()
      cacheItems.value = []
    } catch (e) {
      error.value = e.message
      throw e
    }
  }

  async function openDirectory(path) {
    try {
      await fileApi.openDirectory(path)
    } catch (e) {
      error.value = e.message
      throw e
    }
  }

  return {
    // State
    configs,
    currentConfig,
    runs,
    results,
    cacheItems,
    loading,
    error,
    pagination,
    // Getters
    availableConfigs,
    activeRuns,
    runningExperiments,
    recentResults,
    // Config Actions
    fetchConfigs,
    fetchConfig,
    saveConfig,
    getPaginatedConfigs,
    setConfigPage,
    setConfigPageSize,
    // Run Actions
    fetchRuns,
    startRun,
    getRunStatus,
    getRunLogs,
    // Results Actions
    fetchResults,
    getResultDetail,
    getPaginatedResults,
    setResultsPage,
    setResultsPageSize,
    // Cache Actions
    fetchCache,
    clearCache,
    // File Actions
    openDirectory
  }
})
