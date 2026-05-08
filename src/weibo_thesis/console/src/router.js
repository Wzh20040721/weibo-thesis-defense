import { createRouter, createWebHistory } from 'vue-router'

const routes = [
  {
    path: '/',
    name: 'Dashboard',
    component: () => import('./views/Dashboard.vue')
  },
  {
    path: '/configs',
    name: 'Configs',
    component: () => import('./views/ConfigCenter.vue')
  },
  {
    path: '/configs/:name',
    name: 'ConfigDetail',
    component: () => import('./views/ConfigDetail.vue')
  },
  {
    path: '/experiments',
    name: 'Experiments',
    component: () => import('./views/ExperimentRun.vue')
  },
  {
    path: '/results',
    name: 'Results',
    component: () => import('./views/ResultCenter.vue')
  },
  {
    path: '/cache',
    name: 'Cache',
    component: () => import('./views/CacheCenter.vue')
  }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

export default router
