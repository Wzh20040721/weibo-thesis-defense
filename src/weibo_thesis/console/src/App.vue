<template>
  <div class="app-container">
    <aside class="sidebar">
      <div class="logo">
        <span class="logo-icon"><Activity /></span>
        <span class="logo-text">ML<span>Control</span></span>
      </div>
      <nav class="nav-menu">
        <router-link to="/" class="nav-item" :class="{ active: route.path === '/' }">
          <span class="nav-icon"><LayoutDashboard /></span>
          <span>Dashboard</span>
        </router-link>
        <router-link to="/configs" class="nav-item" :class="{ active: route.path === '/configs' }">
          <span class="nav-icon"><Settings /></span>
          <span>Configs</span>
        </router-link>
        <router-link to="/experiments" class="nav-item" :class="{ active: route.path === '/experiments' }">
          <span class="nav-icon"><Play /></span>
          <span>Experiments</span>
        </router-link>
        <router-link to="/results" class="nav-item" :class="{ active: route.path === '/results' }">
          <span class="nav-icon"><FileText /></span>
          <span>Results</span>
        </router-link>
        <router-link to="/cache" class="nav-item" :class="{ active: route.path === '/cache' }">
          <span class="nav-icon"><Database /></span>
          <span>Cache</span>
        </router-link>
      </nav>
      <div class="sidebar-footer">
        <div class="system-status">
          <span class="status-dot online"></span>
          <span>System Ready</span>
        </div>
      </div>
    </aside>
    <main class="main-content">
      <header class="top-bar">
        <div class="flex items-center justify-between">
          <div>
            <h1 class="page-title">{{ pageTitle }}</h1>
          </div>
          <div class="flex items-center gap-4">
            <div class="relative">
              <Search size="18" class="absolute left-3 top-1/2 -translate-y-1/2 text-[#94A3B8]" />
              <input
                type="text"
                placeholder="Search experiments..."
                class="pl-10 pr-4 py-2 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg text-sm text-[#1E293B] placeholder:text-[#94A3B8] focus:outline-none focus:ring-2 focus:ring-[#6366F1] focus:border-transparent"
              />
            </div>
            <button class="p-2 hover:bg-[#F8FAFC] rounded-lg transition-colors relative">
              <Bell size="20" class="text-[#64748B]" />
              <span class="absolute top-1.5 right-1.5 w-2 h-2 bg-[#EF4444] rounded-full"></span>
            </button>
          </div>
        </div>
      </header>
      <div class="content-area">
        <router-view />
      </div>
    </main>
  </div>
</template>

<script setup>
import { computed, getCurrentInstance } from 'vue'
import { useRoute } from 'vue-router'
import { Activity, LayoutDashboard, Settings, Play, FileText, Database, Search, Bell } from 'lucide-vue-next'

const route = useRoute()
const { proxy } = getCurrentInstance()

const pageTitle = computed(() => {
  const titles = {
    '/': 'Dashboard',
    '/configs': 'Configuration Center',
    '/experiments': 'Experiment Runner',
    '/results': 'Results Center',
    '/cache': 'Cache Management'
  }
  return titles[route.path] || 'ML Control'
})

const refreshData = () => {
  if (proxy.$eventBus) {
    proxy.$eventBus.emit('refresh')
  }
}
</script>

<style scoped>
.app-container {
  display: flex;
  min-height: 100vh;
}
</style>