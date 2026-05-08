<template>
  <div class="config-detail">
    <div class="page-header mb-lg">
      <div class="flex items-center gap-md">
        <button class="btn btn-secondary" @click="$router.push('/configs')">← 返回</button>
        <h2 class="text-mono">{{ configName }}</h2>
      </div>
      <div class="flex gap-md">
        <button class="btn btn-secondary" @click="showYaml = !showYaml">
          {{ showYaml ? '表单视图' : 'YAML视图' }}
        </button>
        <button class="btn btn-secondary">另存为</button>
        <button class="btn btn-primary" @click="saveConfig" :disabled="saving">
          {{ saving ? '保存中...' : '保存' }}
        </button>
      </div>
    </div>

    <div v-if="store.loading" class="loading">
      <div class="spinner"></div>
    </div>

    <div v-else-if="showYaml" class="yaml-view">
      <div class="card">
        <div class="card-header">
          <span class="card-title">YAML 原文</span>
          <button class="btn btn-secondary btn-sm" @click="copyYaml">复制</button>
        </div>
        <div class="card-body">
          <pre class="yaml-content text-mono">{{ yamlContent }}</pre>
        </div>
      </div>
    </div>

    <div v-else class="config-form">
      <div class="tabs">
        <button class="tab" :class="{ active: activeTab === 'basic' }" @click="activeTab = 'basic'">基本信息</button>
        <button class="tab" :class="{ active: activeTab === 'labeling' }" @click="activeTab = 'labeling'">标签配置</button>
        <button class="tab" :class="{ active: activeTab === 'features' }" @click="activeTab = 'features'">特征配置</button>
        <button class="tab" :class="{ active: activeTab === 'model' }" @click="activeTab = 'model'">
          模型配置
          <button class="btn btn-info btn-xs ml-sm" @click.stop="showModelDocs = !showModelDocs">
            {{ showModelDocs ? '隐藏说明' : '模型说明' }}
          </button>
        </button>
        <button class="tab" :class="{ active: activeTab === 'output' }" @click="activeTab = 'output'">输出配置</button>
      </div>

      <!-- Basic Config -->
      <div v-show="activeTab === 'basic'" class="tab-content">
        <div class="card">
          <div class="card-body">
            <div class="form-group">
              <label class="form-label">实验名称</label>
              <input v-model="formData.experiment_name" type="text" class="form-input" />
            </div>
            <div class="form-group">
              <label class="form-label">版本</label>
              <input v-model="formData.experiment_version" type="text" class="form-input" />
            </div>
            <div class="form-group">
              <label class="form-label">描述</label>
              <textarea v-model="formData.description" class="form-input form-textarea"></textarea>
            </div>
            <div class="form-group">
              <label class="form-label">数据版本</label>
              <input v-model="formData.data_version" type="text" class="form-input" />
            </div>
          </div>
        </div>
      </div>

      <!-- Labeling Config -->
      <div v-show="activeTab === 'labeling'" class="tab-content">
        <div class="card">
          <div class="card-body">
            <div class="form-group">
              <label class="form-label">标签方法</label>
              <select v-model="formData.labeling.method" class="form-input form-select">
                <option value="hot_binary_v1">Hot Binary V1</option>
                <option value="hot_binary_v2">Hot Binary V2</option>
              </select>
            </div>
            <div class="form-row">
              <div class="form-group">
                <label class="form-label help-label">
                  <span class="label-text">Selection Quantile</span>
                  <span class="help-icon" @mouseenter="showTooltip('selection_quantile', $event)" @mouseleave="hideTooltip">?</span>
                </label>
                <input v-model.number="formData.labeling.selection_quantile" type="number" step="0.01" min="0" max="1" class="form-input" />
              </div>
              <div class="form-group">
                <label class="form-label help-label">
                  <span class="label-text">Label Quantile</span>
                  <span class="help-icon" @mouseenter="showTooltip('label_quantile', $event)" @mouseleave="hideTooltip">?</span>
                </label>
                <input v-model.number="formData.labeling.label_quantile" type="number" step="0.01" min="0" max="1" class="form-input" />
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Features Config -->
      <div v-show="activeTab === 'features'" class="tab-content">
        <!-- TextFeatureGroup -->
        <div class="card">
          <div class="card-header feature-group-header">
            <div class="feature-group-title">
              <span class="feature-group-icon">T</span>
              <div>
                <span class="card-title">TextFeatureGroup</span>
                <div class="feature-group-subtitle">文本结构特征（长度、标点、URL等）</div>
              </div>
            </div>
            <label class="form-switch">
              <input type="checkbox" v-model="formData.features.text_features.enabled" />
              <span class="switch-slider"></span>
            </label>
          </div>
          <div class="card-body" :class="{ 'disabled-content': !formData.features.text_features.enabled }">
            <div class="feature-grid">
              <label v-for="(enabled, key) in textFeatureDefs" :key="key" class="form-checkbox" :class="{ disabled: !formData.features.text_features.enabled }">
                <input
                  type="checkbox"
                  :checked="formData.features.text_features.features[key]"
                  @change="formData.features.text_features.features[key] = $event.target.checked"
                  :disabled="!formData.features.text_features.enabled"
                />
                <span class="text-mono feature-label">
                  {{ key }}
                  <span class="help-icon" @mouseenter="showTooltip('feature_' + key, $event)" @mouseleave="hideTooltip">?</span>
                </span>
              </label>
            </div>
          </div>
        </div>

        <!-- TimeFeatureGroup -->
        <div class="card mt-md">
          <div class="card-header feature-group-header">
            <div class="feature-group-title">
              <span class="feature-group-icon">⏰</span>
              <div>
                <span class="card-title">TimeFeatureGroup</span>
                <div class="feature-group-subtitle">时间特征（小时、星期、是否周末等）</div>
              </div>
            </div>
            <label class="form-switch">
              <input type="checkbox" v-model="formData.features.time_features.enabled" />
              <span class="switch-slider"></span>
            </label>
          </div>
          <div class="card-body" :class="{ 'disabled-content': !formData.features.time_features.enabled }">
            <div class="feature-grid">
              <label v-for="(def, key) in timeFeatureDefs" :key="key" class="form-checkbox" :class="{ disabled: !formData.features.time_features.enabled }">
                <input
                  type="checkbox"
                  :checked="formData.features.time_features.features[key]"
                  @change="formData.features.time_features.features[key] = $event.target.checked"
                  :disabled="!formData.features.time_features.enabled"
                />
                <span class="text-mono feature-label">
                  {{ key }}
                  <span class="help-icon" @mouseenter="showTooltip('feature_' + key, $event)" @mouseleave="hideTooltip">?</span>
                </span>
              </label>
            </div>
          </div>
        </div>

        <!-- StatFeatureGroup -->
        <div class="card mt-md">
          <div class="card-header feature-group-header">
            <div class="feature-group-title">
              <span class="feature-group-icon">📊</span>
              <div>
                <span class="card-title">StatFeatureGroup</span>
                <div class="feature-group-subtitle">统计特征（互动量描述性统计）</div>
              </div>
            </div>
            <label class="form-switch">
              <input type="checkbox" v-model="formData.features.stat_features.enabled" />
              <span class="switch-slider"></span>
            </label>
          </div>
          <div class="card-body" :class="{ 'disabled-content': !formData.features.stat_features.enabled }">
            <div class="feature-grid">
              <label v-for="(def, key) in statFeatureDefs" :key="key" class="form-checkbox" :class="{ disabled: !formData.features.stat_features.enabled }">
                <input
                  type="checkbox"
                  :checked="formData.features.stat_features.features[key]"
                  @change="formData.features.stat_features.features[key] = $event.target.checked"
                  :disabled="!formData.features.stat_features.enabled"
                />
                <span class="text-mono feature-label">
                  {{ key }}
                  <span class="help-icon" @mouseenter="showTooltip('feature_' + key, $event)" @mouseleave="hideTooltip">?</span>
                </span>
              </label>
            </div>
          </div>
        </div>

        <!-- SentimentFeatureGroup -->
        <div class="card mt-md">
          <div class="card-header feature-group-header">
            <div class="feature-group-title">
              <span class="feature-group-icon">💭</span>
              <div>
                <span class="card-title">SentimentFeatureGroup</span>
                <div class="feature-group-subtitle">情绪特征（需要 sentiment_dir）</div>
              </div>
            </div>
            <label class="form-switch">
              <input type="checkbox" v-model="formData.features.sentiment_features.enabled" />
              <span class="switch-slider"></span>
            </label>
          </div>
          <div class="card-body" :class="{ 'disabled-content': !formData.features.sentiment_features.enabled }">
            <div v-if="formData.features.sentiment_features.enabled" class="form-group mb-md">
              <label class="form-label">Sentiment Directory</label>
              <input v-model="formData.features.sentiment_features.sentiment_dir" type="text" class="form-input" placeholder="data/sentiment" />
            </div>
            <div class="feature-grid">
              <label v-for="(def, key) in sentimentFeatureDefs" :key="key" class="form-checkbox" :class="{ disabled: !formData.features.sentiment_features.enabled }">
                <input
                  type="checkbox"
                  :checked="formData.features.sentiment_features.features[key]"
                  @change="formData.features.sentiment_features.features[key] = $event.target.checked"
                  :disabled="!formData.features.sentiment_features.enabled"
                />
                <span class="text-mono feature-label">
                  {{ key }}
                  <span class="help-icon" @mouseenter="showTooltip('feature_' + key, $event)" @mouseleave="hideTooltip">?</span>
                </span>
              </label>
            </div>
          </div>
        </div>

        <!-- TfidfFeatureGroup -->
        <div class="card mt-md">
          <div class="card-header feature-group-header">
            <div class="feature-group-title">
              <span class="feature-group-icon">📝</span>
              <div>
                <span class="card-title">TfidfFeatureGroup</span>
                <div class="feature-group-subtitle">TF-IDF + SVD 特征</div>
              </div>
            </div>
            <label class="form-switch">
              <input type="checkbox" v-model="formData.features.tfidf.enabled" />
              <span class="switch-slider"></span>
            </label>
          </div>
          <div class="card-body" :class="{ 'disabled-content': !formData.features.tfidf.enabled }">
            <div class="form-row">
              <div class="form-group">
                <label class="form-label help-label">
                  <span class="label-text">Max Features</span>
                  <span class="help-icon" @mouseenter="showTooltip('max_features', $event)" @mouseleave="hideTooltip">?</span>
                </label>
                <input v-model.number="formData.features.tfidf.max_features" type="number" class="form-input" :disabled="!formData.features.tfidf.enabled" />
              </div>
              <div class="form-group">
                <label class="form-label help-label">
                  <span class="label-text">Min DF</span>
                  <span class="help-icon" @mouseenter="showTooltip('min_df', $event)" @mouseleave="hideTooltip">?</span>
                </label>
                <input v-model.number="formData.features.tfidf.min_df" type="number" class="form-input" :disabled="!formData.features.tfidf.enabled" />
              </div>
              <div class="form-group">
                <label class="form-label help-label">
                  <span class="label-text">Max DF</span>
                  <span class="help-icon" @mouseenter="showTooltip('max_df', $event)" @mouseleave="hideTooltip">?</span>
                </label>
                <input v-model.number="formData.features.tfidf.max_df" type="number" step="0.1" class="form-input" :disabled="!formData.features.tfidf.enabled" />
              </div>
            </div>
            <div class="form-row mt-md">
              <div class="form-group">
                <label class="form-label help-label">
                  <span class="label-text">Ngram Range</span>
                  <span class="help-icon" @mouseenter="showTooltip('ngram_range', $event)" @mouseleave="hideTooltip">?</span>
                </label>
                <div class="flex gap-sm items-center">
                  <input v-model.number="formData.features.tfidf.ngram_range[0]" type="number" class="form-input" style="width: 80px" :disabled="!formData.features.tfidf.enabled" />
                  <span>to</span>
                  <input v-model.number="formData.features.tfidf.ngram_range[1]" type="number" class="form-input" style="width: 80px" :disabled="!formData.features.tfidf.enabled" />
                </div>
              </div>
              <div class="form-group">
                <label class="form-label help-label">
                  <span class="label-text">SVD Components</span>
                  <span class="help-icon" @mouseenter="showTooltip('svd_components', $event)" @mouseleave="hideTooltip">?</span>
                </label>
                <input v-model.number="formData.features.tfidf.svd_components" type="number" class="form-input" :disabled="!formData.features.tfidf.enabled" />
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Model Config -->
      <div v-show="activeTab === 'model'" class="tab-content" :class="{ 'with-sidebar': showModelDocs }">
        <!-- Model Documentation Panel - Above Selection -->
        <div v-if="showModelDocs" class="model-docs-sidebar">
          <div class="docs-header">
            <span>模型说明文档</span>
            <button class="btn btn-icon" @click="showModelDocs = false">✕</button>
          </div>
          <div class="docs-content">
            <div v-for="model in availableModels" :key="model.id" class="model-doc-card">
              <div class="doc-model-id">{{ model.id }}</div>
              <div class="doc-model-name">{{ model.name }}</div>
              <div class="doc-description">{{ model.description }}</div>
              <div class="doc-section">
                <div class="doc-section-title">代码定义</div>
                <code class="doc-code">{{ model.codeDef }}</code>
              </div>
              <div class="doc-section">
                <div class="doc-section-title">训练逻辑</div>
                <div class="doc-text">{{ model.trainingLogic }}</div>
              </div>
            </div>
          </div>
        </div>

        <div class="model-config-area">
          <div class="card">
            <div class="card-header">
              <span class="card-title">选择模型</span>
            </div>
            <div class="card-body">
              <div class="model-grid">
                <div
                  v-for="model in availableModels"
                  :key="model.id"
                  class="model-card"
                  :class="{ active: formData.model.name === model.id }"
                  @click="selectModel(model.id)"
                >
                  <div class="model-id">{{ model.id }}</div>
                  <div class="model-name">{{ model.name }}</div>
                  <div class="model-desc">{{ model.shortDesc }}</div>
                </div>
              </div>
            </div>
          </div>

          <!-- Model Parameters -->
          <div class="card mt-md">
            <div class="card-header">
              <span class="card-title">{{ getCurrentModelName() }} - 参数配置</span>
            </div>
            <div class="card-body">
              <!-- Common params for basic models -->
              <template v-if="['xgboost', 'lightgbm', 'random_forest', 'logistic_regression'].includes(formData.model.name)">
                <div class="form-row">
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">N Estimators</span>
                      <span class="help-icon" @mouseenter="showTooltip('n_estimators', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.n_estimators" type="number" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Max Depth</span>
                      <span class="help-icon" @mouseenter="showTooltip('max_depth', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.max_depth" type="number" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Learning Rate</span>
                      <span class="help-icon" @mouseenter="showTooltip('learning_rate', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.learning_rate" type="number" step="0.01" class="form-input" />
                  </div>
                </div>
                <div class="form-row">
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Subsample</span>
                      <span class="help-icon" @mouseenter="showTooltip('subsample', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.subsample" type="number" step="0.1" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Colsample Bytree</span>
                      <span class="help-icon" @mouseenter="showTooltip('colsample_bytree', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.colsample_bytree" type="number" step="0.1" class="form-input" />
                  </div>
                </div>
              </template>

              <!-- Model C: XGBoost with threshold -->
              <template v-if="formData.model.name === 'xgboost_c'">
                <div class="form-row">
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">N Estimators</span>
                      <span class="help-icon" @mouseenter="showTooltip('n_estimators', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.n_estimators" type="number" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Max Depth</span>
                      <span class="help-icon" @mouseenter="showTooltip('max_depth', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.max_depth" type="number" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Prediction Threshold</span>
                      <span class="help-icon" @mouseenter="showTooltip('prediction_threshold', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.prediction_threshold" type="number" step="0.01" min="0" max="1" class="form-input" />
                  </div>
                </div>
                <div class="param-note">
                  <span class="badge badge-info">Model C 特有</span>
                  使用 0.47 而非默认 0.5 作为预测阈值，降低正样本门槛。
                </div>
              </template>

              <!-- Model E: XGBoost with hard negative mining -->
              <template v-if="formData.model.name === 'xgboost_hard_negative'">
                <div class="form-row">
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">N Estimators</span>
                      <span class="help-icon" @mouseenter="showTooltip('n_estimators', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.n_estimators" type="number" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Max Depth</span>
                      <span class="help-icon" @mouseenter="showTooltip('max_depth', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.max_depth" type="number" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Hard Negative Threshold</span>
                      <span class="help-icon" @mouseenter="showTooltip('hard_negative_threshold', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.hard_negative_threshold" type="number" step="0.1" min="0" max="1" class="form-input" />
                  </div>
                </div>
                <div class="form-row">
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Hard Negative Weight</span>
                      <span class="help-icon" @mouseenter="showTooltip('hard_negative_weight', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.hard_negative_weight" type="number" step="0.1" min="1" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Learning Rate</span>
                      <span class="help-icon" @mouseenter="showTooltip('learning_rate', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.learning_rate" type="number" step="0.01" class="form-input" />
                  </div>
                </div>
                <div class="param-note">
                  <span class="badge badge-warning">Model E 特有</span>
                  困难负样本挖掘：识别第一阶段中高概率被误分为正样本的负样本，第二阶段对其加权后重新训练。
                </div>
              </template>

              <!-- Model G: Stacking -->
              <template v-if="formData.model.name === 'stacking'">
                <div class="form-row">
                  <div class="form-group full-width">
                    <label class="form-label">Base Models (基础模型)</label>
                    <div class="base-models">
                      <span class="badge badge-primary">C</span>
                      <span class="badge badge-primary">F</span>
                      <span class="badge badge-primary">H</span>
                    </div>
                    <div class="param-note">
                      Model G 使用 C、F、H 三个模型的预测概率拼接成新特征，再用 Logistic Regression 作为元学习器。
                    </div>
                  </div>
                </div>
              </template>

              <!-- Model H: Two-stage XGBoost -->
              <template v-if="formData.model.name === 'xgboost_two_stage'">
                <div class="form-row">
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">N Estimators</span>
                      <span class="help-icon" @mouseenter="showTooltip('n_estimators', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.n_estimators" type="number" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Target Recall</span>
                      <span class="help-icon" @mouseenter="showTooltip('target_recall', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.target_recall" type="number" step="0.01" min="0" max="1" class="form-input" />
                  </div>
                  <div class="form-group">
                    <label class="form-label help-label">
                      <span class="label-text">Learning Rate</span>
                      <span class="help-icon" @mouseenter="showTooltip('learning_rate', $event)" @mouseleave="hideTooltip">?</span>
                    </label>
                    <input v-model.number="formData.model.learning_rate" type="number" step="0.01" class="form-input" />
                  </div>
                </div>
                <div class="param-note">
                  <span class="badge badge-success">Model H 特有</span>
                  两阶段训练：第一阶段提升召回率找到合适阈值，第二阶段精细调参优化精度。
                </div>
              </template>
            </div>
          </div>
        </div>
      </div>

      <!-- Output Config -->
      <div v-show="activeTab === 'output'" class="tab-content">
        <div class="card">
          <div class="card-body">
            <div class="form-group">
              <label class="form-label">输出目录</label>
              <input v-model="formData.output_dir" type="text" class="form-input" />
            </div>
            <div class="form-row">
              <label class="form-checkbox">
                <input type="checkbox" v-model="formData.save_predictions" />
                <span>保存预测结果</span>
              </label>
              <label class="form-checkbox">
                <input type="checkbox" v-model="formData.save_model" />
                <span>保存模型</span>
              </label>
              <label class="form-checkbox">
                <input type="checkbox" v-model="formData.save_plots" />
                <span>保存图表</span>
              </label>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Tooltip -->
    <div v-if="tooltip.visible" class="tooltip" :style="{ top: tooltip.y + 'px', left: tooltip.x + 'px' }">
      <div class="tooltip-title">{{ tooltip.title }}</div>
      <div class="tooltip-desc">{{ tooltip.desc }}</div>
      <div class="tooltip-code">
        <div class="tooltip-code-label">代码定义:</div>
        <code>{{ tooltip.codeDef }}</code>
      </div>
      <div class="tooltip-code">
        <div class="tooltip-code-label">代码使用:</div>
        <code>{{ tooltip.codeUsage }}</code>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, watch } from 'vue'
import { useRoute } from 'vue-router'
import { useExperimentStore } from '../stores/experiment'
import yaml from 'js-yaml'

const route = useRoute()
const store = useExperimentStore()

const configName = computed(() => route.params.name)
const activeTab = ref('basic')
const showYaml = ref(false)
const saving = ref(false)

// Tooltip state
const tooltip = ref({
  visible: false,
  x: 0,
  y: 0,
  title: '',
  desc: '',
  codeDef: '',
  codeUsage: ''
})

// Parameter descriptions with code references
const paramDescriptions = {
  // Labeling params
  selection_quantile: {
    title: 'Selection Quantile (选择分位数)',
    desc: '用于校准的高互动帖子百分比。仅使用前 X% 的帖子来计算指标权重。例如 0.8 表示只使用总互动数 top 20% 的帖子来校准权重。',
    codeDef: 'src/weibo_thesis/labeling/build_labels.py:152\ndef build_labels(df, selection_quantile: float = 0.8, ...)',
    codeUsage: 'src/weibo_thesis/labeling/build_labels.py:186-190\ncalibration_frame, selection_threshold = _calibration_subset(\n    labeled,\n    selection_quantile=selection_quantile,\n    value_columns=value_columns,\n)'
  },
  label_quantile: {
    title: 'Label Quantile (标签分位数)',
    desc: '被标记为"热门"的帖子百分比。前 Y% 热度的帖子被标记为 is_hot=1。例如 0.8 表示 top 20% 热度的帖子为正样本。',
    codeDef: 'src/weibo_thesis/labeling/build_labels.py:153\ndef build_labels(df, label_quantile: float = 0.8, ...)',
    codeUsage: 'src/weibo_thesis/labeling/build_labels.py:197-198\nthreshold = float(labeled["heat_score"].quantile(label_quantile))\nlabeled["is_hot"] = (labeled["heat_score"] >= threshold).astype(int)'
  },

  // TF-IDF params
  max_features: {
    title: 'Max Features (最大特征数)',
    desc: 'TF-IDF 矩阵的最大词数。限制 vocabulary 大小，防止过拟合和内存问题。',
    codeDef: 'src/weibo_thesis/features/tfidf_features.py\nX_tfidf, names, _, _, _ = build_tfidf_features(\n    df, max_features=..., ...)',
    codeUsage: 'src/weibo_thesis/features/tfidf_features.py\nvectorizer = TfidfVectorizer(max_features=max_features, ...)'
  },
  min_df: {
    title: 'Min DF (最小文档频率)',
    desc: '词必须出现在至少 min_df 个文档中才会被保留。过滤掉太罕见的词。',
    codeDef: 'sklearn.feature_extraction.text.TfidfVectorizer\nmin_df: int, default=1',
    codeUsage: 'src/weibo_thesis/features/tfidf_features.py\nvectorizer = TfidfVectorizer(min_df=min_df, ...)'
  },
  max_df: {
    title: 'Max DF (最大文档频率)',
    desc: '词出现在超过 max_df 比例的文档中会被丢弃。过滤掉太常见的词（如停用词）。',
    codeDef: 'sklearn.feature_extraction.text.TfidfVectorizer\nmax_df: float, default=1.0',
    codeUsage: 'src/weibo_thesis/features/tfidf_features.py\nvectorizer = TfidfVectorizer(max_df=max_df, ...)'
  },
  ngram_range: {
    title: 'N-gram Range (N元语法范围)',
    desc: '提取的 n-gram 范围。[1,2] 表示同时提取单词和二元词组（如"机器学习"）。',
    codeDef: 'sklearn.feature_extraction.text.TfidfVectorizer\nngram_range: tuple, default=(1, 1)',
    codeUsage: 'src/weibo_thesis/features/tfidf_features.py\nvectorizer = TfidfVectorizer(ngram_range=ngram_range, ...)'
  },
  svd_components: {
    title: 'SVD Components (SVD 成分数)',
    desc: '使用 SVD 降维后的成分数。将稀疏 TF-IDF 矩阵降维到 svd_components 维。',
    codeDef: 'src/weibo_thesis/features/tfidf_features.py\nsvd = TruncatedSVD(n_components=svd_components)',
    codeUsage: 'src/weibo_thesis/features/tfidf_features.py\nX_tfidf_svd = svd.fit_transform(X_tfidf)'
  },

  // Model params
  n_estimators: {
    title: 'N Estimators (树的数量)',
    desc: 'XGBoost/LightGBM/RF 中的树的数量。越多越强但可能过拟合，计算成本也更高。',
    codeDef: 'xgboost.XGBClassifier(n_estimators=...)\nlightgbm.LGBMClassifier(n_estimators=...)',
    codeUsage: 'src/weibo_thesis/models/model_factory.py\nmodel = ModelFactory.create(config)\n# n_estimators passed to XGBClassifier/LGBMClassifier'
  },
  max_depth: {
    title: 'Max Depth (最大深度)',
    desc: '单棵树的最大深度。限制树的复杂度，防止过拟合。值越大模型越复杂。',
    codeDef: 'xgboost.XGBClassifier(max_depth=...)\nsklearn.ensemble.RandomForestClassifier(max_depth=...)',
    codeUsage: 'src/weibo_thesis/models/model_factory.py\nXGBClassifier(max_depth=max_depth, ...)'
  },
  learning_rate: {
    title: 'Learning Rate (学习率)',
    desc: '梯度下降的学习率。每棵树对最终预测的贡献程度。值越小越保守，需要更多树。',
    codeDef: 'xgboost.XGBClassifier(learning_rate=...)\nlightgbm.LGBMClassifier(learning_rate=...)',
    codeUsage: 'src/weibo_thesis/models/model_factory.py\nXGBClassifier(learning_rate=learning_rate, ...)'
  },
  subsample: {
    title: 'Subsample (采样比例)',
    desc: '每棵树随机采样的训练数据比例。1.0 表示使用全部数据。降低可防止过拟合。',
    codeDef: 'xgboost.XGBClassifier(subsample=...)',
    codeUsage: 'src/weibo_thesis/models/model_factory.py\nXGBClassifier(subsample=subsample, ...)'
  },
  colsample_bytree: {
    title: 'Colsample Bytree (列采样)',
    desc: '每棵树随机采样的特征比例。1.0 表示使用全部特征。增加模型多样性。',
    codeDef: 'xgboost.XGBClassifier(colsample_bytree=...)',
    codeUsage: 'src/weibo_thesis/models/model_factory.py\nXGBClassifier(colsample_bytree=colsample_bytree, ...)'
  },

  // Special model params
  prediction_threshold: {
    title: 'Prediction Threshold (预测阈值)',
    desc: '预测时使用的概率阈值。默认0.5，降低可提高召回率（减少漏检）。Model C 使用 0.47。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:381\nclass XGBoostCThresholder',
    codeUsage: 'src/weibo_thesis/models/model_trainer.py:251-253\nif hasattr(self, "prediction_threshold") and self.prediction_threshold != 0.5:\n    proba = self.estimator.predict_proba(X)\n    return (proba[:, 1] >= self.prediction_threshold).astype(int)'
  },
  hard_negative_threshold: {
    title: 'Hard Negative Threshold (困难负样本阈值)',
    desc: '第一阶段预测概率高于此值的负样本被视为"困难负样本"。Model E 使用 0.6。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:420\nhard_negatives = (np.asarray(y) == 0) & (probs > params.hard_negative_threshold)',
    codeUsage: 'src/weibo_thesis/models/model_trainer.py:420\nhard_negatives = (np.asarray(y) == 0) & (probs > params.hard_negative_threshold)'
  },
  hard_negative_weight: {
    title: 'Hard Negative Weight (困难负样本权重)',
    desc: '困难负样本在第二阶段训练时的采样权重。值越大模型越关注这些难分类样本。Model E 使用 1.8。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:424\nsample_weight[hard_negatives] *= params.hard_negative_weight',
    codeUsage: 'src/weibo_thesis/models/model_trainer.py:424\nsample_weight[hard_negatives] *= params.hard_negative_weight'
  },
  target_recall: {
    title: 'Target Recall (目标召回率)',
    desc: 'Model H 第一阶段训练时瞄定的目标召回率。值越高，正样本检出越多。Model H 使用 0.98。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:513-518\nfor thresh in thresholds:\n    preds = (probs >= thresh).astype(int)\n    recall = (preds & np.asarray(y)).sum() / max(1, np.asarray(y).sum())\n    if recall >= target_recall and thresh < best_threshold:\n        best_threshold = thresh',
    codeUsage: 'src/weibo_thesis/models/model_trainer.py:479-532\nclass TwoStageXGBoostTrainer'
  },

  // Feature params
  feature_text_length: {
    title: 'text_length (文本长度)',
    desc: '帖子的字符数',
    codeDef: 'src/weibo_thesis/features/text_features.py\ndef build_text_features(df, enabled_features, fit=True)',
    codeUsage: 'src/weibo_thesis/features/text_features.py\ntext_length = df["text"].str.len()'
  },
  feature_question_count: {
    title: 'question_count (问号数量)',
    desc: '帖子中问号(?)的数量',
    codeDef: 'src/weibo_thesis/features/text_features.py\nquestion_count = df["text"].str.count(r"\\?")',
    codeUsage: 'src/weibo_thesis/features/text_features.py\ntext_length = df["text"].str.len()'
  },
  feature_exclaim_count: {
    title: 'exclaim_count (感叹号数量)',
    desc: '帖子中感叹号(!)的数量',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_sentence_count: {
    title: 'sentence_count (句子数)',
    desc: '帖子中句子的数量（按标点分割）',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_avg_sentence_length: {
    title: 'avg_sentence_length (平均句长)',
    desc: '每句话的平均字符数',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_punctuation_count: {
    title: 'punctuation_count (标点总数)',
    desc: '帖子中标点符号的总数',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_punctuation_density: {
    title: 'punctuation_density (标点密度)',
    desc: '标点数/总字符数',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_has_link: {
    title: 'has_link (是否含链接)',
    desc: '帖子是否包含URL链接（0/1）',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_mention_count: {
    title: 'mention_count (@提及数)',
    desc: '@用户名 的数量',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_topic_count: {
    title: 'topic_count (话题数)',
    desc: '#话题标签# 的数量',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_digit_count: {
    title: 'digit_count (数字数量)',
    desc: '帖子中数字的个数',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_token_count: {
    title: 'token_count (分词数量)',
    desc: 'jieba 分词后的词数',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_type_token_ratio: {
    title: 'type_token_ratio (类符类符比)',
    desc: '独特词数/总词数，反映词汇多样性',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_ai_term_count: {
    title: 'ai_term_count (AI词汇数)',
    desc: '帖子中 AI 相关词汇的出现次数',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_positive_hint_count: {
    title: 'positive_hint_count (正向暗示词数)',
    desc: '正向情感暗示词（如"赞""好"）的出现次数',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  feature_negative_hint_count: {
    title: 'negative_hint_count (负向暗示词数)',
    desc: '负向情感暗示词（如"差""烂"）的出现次数',
    codeDef: 'src/weibo_thesis/features/text_features.py',
    codeUsage: 'src/weibo_thesis/features/text_features.py'
  },
  // Sentiment features
  feature_sentiment_score: {
    title: 'sentiment_score (单帖情感分数)',
    desc: '从预计算的情绪分析结果中读取的单帖情感分数',
    codeDef: 'src/weibo_thesis/features/sentiment_features.py:85\ndf["情感分数"]',
    codeUsage: 'src/weibo_thesis/features/sentiment_features.py:101\nmapping[int(mid_val)] = float(score_val)'
  },
  feature_sentiment_index_daily: {
    title: 'sentiment_index_daily (日度情感指数)',
    desc: '帖子发布当日的情绪指数',
    codeDef: 'src/weibo_thesis/features/sentiment_features.py\n_sentiment_index_daily',
    codeUsage: 'src/weibo_thesis/features/sentiment_features.py'
  },
  feature_sentiment_index_monthly_mean: {
    title: 'sentiment_index_monthly_mean (月度平均情感指数)',
    desc: '帖子发布当月的日度情绪均值',
    codeDef: 'src/weibo_thesis/features/sentiment_features.py\n_sentiment_index_monthly_mean',
    codeUsage: 'src/weibo_thesis/features/sentiment_features.py'
  },
  // Time features
  feature_dayofweek: {
    title: 'dayofweek (星期几)',
    desc: '发帖时间是一周中的第几天（0-6）',
    codeDef: 'src/weibo_thesis/features/time_features.py\npd.to_datetime(df["created_at"]).dt.dayofweek',
    codeUsage: 'src/weibo_thesis/features/time_features.py'
  },
  feature_is_am: {
    title: 'is_am (是否上午)',
    desc: '发帖时间是否在上午（0/1）',
    codeDef: 'src/weibo_thesis/features/time_features.py',
    codeUsage: 'src/weibo_thesis/features/time_features.py'
  },
  feature_is_weekend: {
    title: 'is_weekend (是否周末)',
    desc: '是否周末（周六/日）（0/1）',
    codeDef: 'src/weibo_thesis/features/time_features.py',
    codeUsage: 'src/weibo_thesis/features/time_features.py'
  },
  feature_is_holiday: {
    title: 'is_holiday (是否节假日)',
    desc: '是否为中国法定节假日（使用 chinese_calendar 库判断）（0/1）',
    codeDef: 'src/weibo_thesis/features/time_features.py:15\nfrom chinese_calendar import is_holiday',
    codeUsage: 'src/weibo_thesis/features/time_features.py\nis_holiday = df["created_at"].dt.date.apply(is_holiday)'
  },
  // Stat features
  feature_comment_num: {
    title: 'comment_num (评论数)',
    desc: '帖子的原始评论数',
    codeDef: 'src/weibo_thesis/features/stat_features.py\ndf["comment_num"]',
    codeUsage: 'src/weibo_thesis/features/stat_features.py'
  },
  feature_star_num: {
    title: 'star_num (点赞数)',
    desc: '帖子的原始点赞数',
    codeDef: 'src/weibo_thesis/features/stat_features.py\ndf["star_num"]',
    codeUsage: 'src/weibo_thesis/features/stat_features.py'
  },
  feature_retweet_num: {
    title: 'retweet_num (转发数)',
    desc: '帖子的原始转发数',
    codeDef: 'src/weibo_thesis/features/stat_features.py\ndf["retweet_num"]',
    codeUsage: 'src/weibo_thesis/features/stat_features.py'
  },
  feature_log_comment: {
    title: 'log_comment (评论数对数)',
    desc: 'log(1 + comment_num)，压缩大值',
    codeDef: 'src/weibo_thesis/features/stat_features.py\nnp.log1p(df["comment_num"])',
    codeUsage: 'src/weibo_thesis/features/stat_features.py'
  },
  feature_log_star: {
    title: 'log_star (点赞数对数)',
    desc: 'log(1 + star_num)，压缩大值',
    codeDef: 'src/weibo_thesis/features/stat_features.py',
    codeUsage: 'src/weibo_thesis/features/stat_features.py'
  },
  feature_log_retweet: {
    title: 'log_retweet (转发数对数)',
    desc: 'log(1 + retweet_num)，压缩大值',
    codeDef: 'src/weibo_thesis/features/stat_features.py',
    codeUsage: 'src/weibo_thesis/features/stat_features.py'
  },
  feature_total_engagement: {
    title: 'total_engagement (总互动数)',
    desc: 'comment_num + star_num + retweet_num',
    codeDef: 'src/weibo_thesis/features/stat_features.py\ndf["comment_num"] + df["star_num"] + df["retweet_num"]',
    codeUsage: 'src/weibo_thesis/features/stat_features.py'
  },
}

const showTooltip = (key, event) => {
  const desc = paramDescriptions[key]
  if (!desc) return

  const rect = event.target.getBoundingClientRect()
  tooltip.value = {
    visible: true,
    x: rect.right + 10,
    y: rect.top,
    title: desc.title,
    desc: desc.desc,
    codeDef: desc.codeDef,
    codeUsage: desc.codeUsage
  }
}

const hideTooltip = () => {
  tooltip.value.visible = false
}

// Model documentation sidebar
const showModelDocs = ref(false)

// Available models with full documentation
const availableModels = [
  {
    id: 'xgboost',
    name: 'XGBoost (标准版)',
    shortDesc: '标准 XGBoost 分类器',
    description: '标准 XGBoost 梯度提升树分类器，适用于大多数场景。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:344\nclass XGBoostTrainer(BaseModelTrainer)',
    trainingLogic: '直接使用 XGBoost 训练，通过 early stopping 防止过拟合。'
  },
  {
    id: 'lightgbm',
    name: 'LightGBM',
    shortDesc: '轻量级梯度提升',
    description: 'Microsoft 开发的轻量级梯度提升框架，训练速度更快。',
    codeDef: 'src/weibo_thesis/models/model_factory.py:159\nclass LightGBMWrapper(BinaryClassificationModel)',
    trainingLogic: '使用 LightGBM 的 histogram-based 算法训练。'
  },
  {
    id: 'logistic_regression',
    name: 'Logistic Regression',
    shortDesc: '逻辑回归',
    description: '线性逻辑回归分类器，可解释性强。',
    codeDef: 'src/weibo_thesis/models/model_factory.py:126\nclass LogisticRegressionWrapper',
    trainingLogic: '使用 sklearn LogisticRegression，class_weight="balanced" 处理不平衡。'
  },
  {
    id: 'random_forest',
    name: 'Random Forest',
    shortDesc: '随机森林',
    description: '随机森林集成学习方法。',
    codeDef: 'src/weibo_thesis/models/model_factory.py:206\nclass RandomForestWrapper',
    trainingLogic: '使用 sklearn RandomForestClassifier，class_weight="balanced_subsample"。'
  },
  {
    id: 'xgboost_c',
    name: 'Model C (阈值版)',
    shortDesc: 'XGBoost + 0.47 阈值',
    description: 'XGBoost 分类器，使用 0.47 而非默认 0.5 作为预测阈值，降低正样本门槛提高召回。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:381\nclass XGBoostCThresholder(XGBoostTrainer)',
    trainingLogic: '继承 XGBoost 训练逻辑，但 predict 时使用 prediction_threshold=0.47 而非 0.5。'
  },
  {
    id: 'xgboost_hard_negative',
    name: 'Model E (困难负样本)',
    shortDesc: 'XGBoost + 困难负样本挖掘',
    description: 'XGBoost + 困难负样本挖掘两阶段训练，提升对难分类样本的识别能力。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:390\nclass XGBoostHardNegativeTrainer(XGBoostTrainer)',
    trainingLogic: '第一阶段训基本模型；第二阶段识别高概率误分负样本(hard negatives)，对其加权后再训练。'
  },
  {
    id: 'stacking',
    name: 'Model G (Stacking)',
    shortDesc: 'C+F+H 堆叠集成',
    description: '使用 C、F、H 三个模型的预测概率拼接成新特征，用 Logistic Regression 做元学习器。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:535\nclass StackingTrainer(BaseModelTrainer)',
    trainingLogic: '收集 C/F/H 的 predict_proba，拼接成 (n_samples, 6) 特征，训练 LR 元学习器。'
  },
  {
    id: 'xgboost_two_stage',
    name: 'Model H (两阶段)',
    shortDesc: 'XGBoost 两阶段召回优化',
    description: '两阶段 XGBoost：第一阶段提升召回找到阈值，第二阶段精细调参。',
    codeDef: 'src/weibo_thesis/models/model_trainer.py:479\nclass TwoStageXGBoostTrainer(BaseModelTrainer)',
    trainingLogic: 'Stage 1: 高 scale_pos_weight 训模型找 target_recall 阈值；Stage 2: 精细调参。'
  },
]

const getCurrentModelName = () => {
  const model = availableModels.find(m => m.id === formData.value.model.name)
  return model ? model.name : formData.value.model.name
}

const selectModel = (modelId) => {
  formData.value.model.name = modelId
  // Reset model params based on type
  if (modelId === 'xgboost_c') {
    formData.value.model = {
      name: 'xgboost_c',
      n_estimators: 300,
      max_depth: 4,
      learning_rate: 0.06,
      subsample: 0.9,
      colsample_bytree: 0.9,
      prediction_threshold: 0.47
    }
  } else if (modelId === 'xgboost_hard_negative') {
    formData.value.model = {
      name: 'xgboost_hard_negative',
      n_estimators: 250,
      max_depth: 4,
      learning_rate: 0.06,
      subsample: 0.9,
      colsample_bytree: 0.9,
      hard_negative_threshold: 0.6,
      hard_negative_weight: 1.8
    }
  } else if (modelId === 'xgboost_two_stage') {
    formData.value.model = {
      name: 'xgboost_two_stage',
      n_estimators: 150,
      max_depth: 4,
      learning_rate: 0.08,
      subsample: 0.9,
      colsample_bytree: 0.9,
      target_recall: 0.98
    }
  } else if (modelId === 'stacking') {
    formData.value.model = {
      name: 'stacking',
      base_models: ['C', 'F', 'H']
    }
  } else if (modelId === 'logistic_regression') {
    formData.value.model = {
      name: 'logistic_regression',
      max_iter: 1000,
      class_weight: 'balanced',
      solver: 'liblinear'
    }
  } else {
    formData.value.model = {
      name: modelId,
      n_estimators: 300,
      max_depth: 4,
      learning_rate: 0.06,
      subsample: 0.9,
      colsample_bytree: 0.9
    }
  }
}

// Feature group definitions (all available features)
const textFeatureDefs = {
  text_length: '字符数',
  question_count: '问号数量',
  exclaim_count: '感叹号数量',
  sentence_count: '句子数量',
  avg_sentence_length: '平均句长',
  punctuation_count: '标点总数',
  punctuation_density: '标点密度',
  has_link: '是否含链接',
  mention_count: '@提及数',
  topic_count: '#话题#数',
  digit_count: '数字数量',
  token_count: '分词数量',
  type_token_ratio: '类符类符比',
  ai_term_count: 'AI词汇数',
  positive_hint_count: '正向暗示词数',
  negative_hint_count: '负向暗示词数',
}

const timeFeatureDefs = {
  dayofweek: '星期几 (0-6)',
  is_am: '是否上午',
  is_weekend: '是否周末',
  is_holiday: '是否节假日',
}

const statFeatureDefs = {
  comment_num: '评论数',
  star_num: '点赞数',
  retweet_num: '转发数',
  log_comment: '评论数对数',
  log_star: '点赞数对数',
  log_retweet: '转发数对数',
  total_engagement: '总互动数',
  engagement_ratio_comment_star: '评论/点赞比',
  engagement_ratio_retweet_comment: '转发/评论比',
}

const sentimentFeatureDefs = {
  sentiment_score: '单帖情感分数',
  sentiment_index_daily: '日度情感指数',
  sentiment_index_monthly_mean: '月度平均情感指数',
}

const defaultFormData = {
  experiment_name: 'default_experiment',
  experiment_version: 'v1',
  description: '',
  data_version: 'weibo_ai_cleaned',
  labeling: {
    method: 'hot_binary_v1',
    selection_quantile: 0.8,
    label_quantile: 0.8
  },
  features: {
    text_features: {
      enabled: true,
      features: {
        text_length: true,
        question_count: true,
        exclaim_count: true,
        sentence_count: true,
        avg_sentence_length: true,
        punctuation_count: true,
        punctuation_density: true,
        has_link: true,
        mention_count: true,
        topic_count: true,
        digit_count: true,
        token_count: true,
        type_token_ratio: true,
        ai_term_count: true,
        positive_hint_count: true,
        negative_hint_count: true,
      }
    },
    time_features: {
      enabled: true,
      features: {
        dayofweek: true,
        is_am: true,
        is_weekend: true,
        is_holiday: true,
      }
    },
    stat_features: {
      enabled: true,
      features: {
        comment_num: true,
        star_num: true,
        retweet_num: true,
        log_comment: true,
        log_star: true,
        log_retweet: true,
        total_engagement: true,
        engagement_ratio_comment_star: true,
        engagement_ratio_retweet_comment: true,
      }
    },
    sentiment_features: {
      enabled: false,
      sentiment_dir: 'data/sentiment',
      features: {
        sentiment_score: true,
        sentiment_index_daily: true,
        sentiment_index_monthly_mean: true,
      }
    },
    tfidf: {
      enabled: true,
      max_features: 1000,
      min_df: 50,
      max_df: 0.9,
      ngram_range: [1, 2],
      svd_components: 20
    }
  },
  model: {
    name: 'xgboost',
    n_estimators: 300,
    max_depth: 4,
    learning_rate: 0.06,
    subsample: 0.9,
    colsample_bytree: 0.9
  },
  output_dir: 'experiments/results',
  save_predictions: true,
  save_model: false,
  save_plots: true
}

const formData = ref({ ...defaultFormData })

const yamlContent = computed(() => {
  return yaml.dump(formData.value, { allowUnicode: true, defaultFlowStyle: false })
})

const copyYaml = async () => {
  await navigator.clipboard.writeText(yamlContent.value)
}

const saveConfig = async () => {
  saving.value = true
  try {
    await store.saveConfig(configName.value, formData.value)
  } catch (e) {
    console.error('Failed to save config:', e)
  } finally {
    saving.value = false
  }
}

const loadConfig = async () => {
  const data = await store.fetchConfig(configName.value)
  if (data && data.content) {
    formData.value = { ...defaultFormData, ...data.content }
    // Ensure nested objects exist
    if (!formData.value.labeling) formData.value.labeling = defaultFormData.labeling
    if (!formData.value.features) formData.value.features = defaultFormData.features
    if (!formData.value.model) formData.value.model = defaultFormData.model

    // Helper to ensure feature group has proper structure
    const ensureFeatureGroup = (groupName, defaultEnabled, defaultFeatures = {}) => {
      const group = formData.value.features[groupName]
      // Handle undefined, null, or non-object values (like boolean false)
      if (!group || typeof group !== 'object') {
        formData.value.features[groupName] = {
          enabled: defaultEnabled,
          features: { ...defaultFeatures }
        }
        return
      }
      // Ensure features object exists
      if (!group.features || typeof group.features !== 'object') {
        group.features = { ...defaultFeatures }
      }
    }

    // Ensure text_features with all features
    const textDefaultFeatures = {}
    Object.keys(textFeatureDefs).forEach(k => textDefaultFeatures[k] = true)
    ensureFeatureGroup('text_features', true, textDefaultFeatures)
    for (const key of Object.keys(textFeatureDefs)) {
      if (formData.value.features.text_features.features[key] === undefined) {
        formData.value.features.text_features.features[key] = true
      }
    }

    // Ensure time_features with all features
    const timeDefaultFeatures = {}
    Object.keys(timeFeatureDefs).forEach(k => timeDefaultFeatures[k] = true)
    ensureFeatureGroup('time_features', true, timeDefaultFeatures)
    for (const key of Object.keys(timeFeatureDefs)) {
      if (formData.value.features.time_features.features[key] === undefined) {
        formData.value.features.time_features.features[key] = true
      }
    }

    // Ensure stat_features with all features
    const statDefaultFeatures = {}
    Object.keys(statFeatureDefs).forEach(k => statDefaultFeatures[k] = true)
    ensureFeatureGroup('stat_features', true, statDefaultFeatures)
    for (const key of Object.keys(statFeatureDefs)) {
      if (formData.value.features.stat_features.features[key] === undefined) {
        formData.value.features.stat_features.features[key] = true
      }
    }

    // Ensure sentiment_features
    const sentimentDefaultFeatures = {
      sentiment_score: true,
      sentiment_index_daily: true,
      sentiment_index_monthly_mean: true,
    }
    ensureFeatureGroup('sentiment_features', false, sentimentDefaultFeatures)
    for (const key of Object.keys(sentimentFeatureDefs)) {
      if (formData.value.features.sentiment_features.features[key] === undefined) {
        formData.value.features.sentiment_features.features[key] = true
      }
    }

    // Ensure tfidf
    if (!formData.value.features.tfidf) {
      formData.value.features.tfidf = {
        enabled: true,
        max_features: 1000,
        min_df: 50,
        max_df: 0.9,
        ngram_range: [1, 2],
        svd_components: 20
      }
    }

    // Ensure special model params exist
    const modelName = formData.value.model.name
    if (modelName === 'xgboost_c' && !formData.value.model.prediction_threshold) {
      formData.value.model.prediction_threshold = 0.47
    } else if (modelName === 'xgboost_hard_negative') {
      if (!formData.value.model.hard_negative_threshold) formData.value.model.hard_negative_threshold = 0.6
      if (!formData.value.model.hard_negative_weight) formData.value.model.hard_negative_weight = 1.8
    } else if (modelName === 'xgboost_two_stage' && !formData.value.model.target_recall) {
      formData.value.model.target_recall = 0.98
    } else if (modelName === 'stacking' && !formData.value.model.base_models) {
      formData.value.model.base_models = ['C', 'F', 'H']
    }
  }
}

onMounted(() => {
  loadConfig()
})

watch(configName, () => {
  loadConfig()
})
</script>

<style scoped>
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.form-row {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: var(--spacing-md);
}

.feature-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: var(--spacing-sm);
}

.yaml-content {
  background: var(--bg-primary);
  padding: var(--spacing-md);
  border-radius: var(--radius-md);
  font-size: 12px;
  overflow-x: auto;
  max-height: 600px;
  white-space: pre-wrap;
  word-break: break-word;
}

.btn-sm {
  padding: 4px 8px;
  font-size: 12px;
}

.tab-content {
  animation: fadeIn 0.2s ease;
}

@keyframes fadeIn {
  from { opacity: 0; }
  to { opacity: 1; }
}

/* Help tooltip styles */
.help-label {
  display: flex;
  align-items: center;
  gap: 6px;
}

.help-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--accent-mint);
  color: var(--bg-primary);
  font-size: 11px;
  font-weight: 600;
  cursor: help;
  opacity: 0.7;
  transition: opacity 0.2s;
}

.help-icon:hover {
  opacity: 1;
}

.feature-label {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.feature-label .help-icon {
  width: 14px;
  height: 14px;
  font-size: 10px;
}

/* Tooltip */
.tooltip {
  position: fixed;
  z-index: 9999;
  max-width: 420px;
  background: var(--bg-card);
  border: 1px solid var(--accent-mint);
  border-radius: var(--radius-md);
  padding: 12px 16px;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
  pointer-events: none;
}

.tooltip-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--accent-mint);
  margin-bottom: 8px;
  font-family: 'JetBrains Mono', monospace;
}

.tooltip-desc {
  font-size: 13px;
  color: var(--text-secondary);
  line-height: 1.5;
  margin-bottom: 10px;
}

.tooltip-code {
  background: var(--bg-primary);
  border-radius: 4px;
  padding: 6px 10px;
  margin-top: 6px;
}

.tooltip-code-label {
  font-size: 11px;
  color: var(--text-muted);
  margin-bottom: 4px;
}

.tooltip code {
  font-family: 'JetBrains Mono', 'Consolas', monospace;
  font-size: 11px;
  color: var(--accent-mint);
  white-space: pre-wrap;
  word-break: break-all;
}

/* Model Config Layout */
.config-form.with-sidebar {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-lg);
}

.model-config-area {
  flex: 1;
  min-width: 0;
}

.config-form.with-sidebar .model-config-area {
  flex: 1;
  min-width: 0;
}

/* Model Selection Grid */
.model-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: var(--spacing-md);
}

.model-card {
  background: var(--bg-primary);
  border: 2px solid var(--border-color);
  border-radius: var(--radius-md);
  padding: var(--spacing-md);
  cursor: pointer;
  transition: all var(--transition-fast);
}

.model-card:hover {
  border-color: var(--accent-mint);
  background: var(--bg-card);
}

.model-card.active {
  border-color: var(--accent-mint);
  background: rgba(78, 205, 196, 0.1);
}

.model-id {
  font-family: 'JetBrains Mono', monospace;
  font-size: 20px;
  font-weight: 700;
  color: var(--accent-mint);
  margin-bottom: 4px;
}

.model-name {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  margin-bottom: 4px;
}

.model-desc {
  font-size: 11px;
  color: var(--text-muted);
}

/* Model Parameters */
.param-note {
  margin-top: var(--spacing-md);
  padding: var(--spacing-md);
  background: var(--bg-primary);
  border-radius: var(--radius-md);
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.5;
}

.full-width {
  grid-column: 1 / -1;
}

.base-models {
  display: flex;
  gap: var(--spacing-sm);
  margin-bottom: var(--spacing-sm);
}

/* Model Documentation Panel - Above Model Selection */
.model-docs-sidebar {
  background: var(--bg-secondary);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  margin-bottom: var(--spacing-md);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  box-shadow: var(--shadow-sm);
}

.docs-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: var(--spacing-xs) var(--spacing-md);
  border-bottom: 1px solid var(--border-color);
  font-weight: 600;
  font-size: 11px;
  color: var(--accent-mint);
  background: var(--bg-card);
  letter-spacing: 0.5px;
}

.docs-content {
  flex: 1;
  overflow-x: auto;
  overflow-y: hidden;
  padding: var(--spacing-sm) var(--spacing-md);
  display: flex;
  gap: var(--spacing-sm);
}

.model-doc-card {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: var(--spacing-sm);
  min-width: 240px;
  max-width: 280px;
  flex-shrink: 0;
  transition: all 0.2s;
}

.model-doc-card:hover {
  border-color: var(--accent-mint);
}

.doc-model-id {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px;
  font-weight: 600;
  color: var(--bg-card);
  background: var(--accent-mint);
  padding: 1px 6px;
  border-radius: 2px;
  margin-bottom: 4px;
}

.doc-model-name {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-primary);
  margin-bottom: 4px;
}

.doc-description {
  font-size: 10px;
  color: var(--text-secondary);
  line-height: 1.4;
  margin-bottom: 6px;
}

.doc-section {
  margin-top: 6px;
  padding-top: 6px;
  border-top: 1px dashed var(--border-subtle);
}

.doc-section-title {
  font-size: 9px;
  font-weight: 600;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.5px;
  margin-bottom: 3px;
}

.doc-code {
  display: block;
  background: var(--bg-primary);
  border: 1px solid var(--border-subtle);
  border-radius: 3px;
  padding: 3px 6px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 9px;
  color: var(--accent-mint);
  white-space: pre-wrap;
  word-break: break-all;
  max-height: 30px;
  overflow-y: auto;
  line-height: 1.3;
}

.doc-text {
  font-size: 10px;
  color: var(--text-secondary);
  line-height: 1.4;
}

/* Tab button for docs */
.tab {
  position: relative;
}

.tab .btn-info {
  margin-left: var(--spacing-sm);
  padding: 2px 8px;
  font-size: 10px;
  background: var(--accent-mint);
  color: var(--bg-primary);
  border: none;
  border-radius: var(--radius-sm);
  cursor: pointer;
}

.tab .btn-info:hover {
  opacity: 0.8;
}

/* Badges */
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: var(--radius-sm);
  font-size: 11px;
  font-weight: 600;
}

.badge-info {
  background: rgba(78, 205, 196, 0.2);
  color: var(--accent-mint);
}

.badge-warning {
  background: rgba(255, 193, 7, 0.2);
  color: #ffc107;
}

.badge-success {
  background: rgba(40, 167, 69, 0.2);
  color: #28a745;
}

.badge-primary {
  background: rgba(78, 205, 196, 0.2);
  color: var(--accent-mint);
}

/* Feature Group Styles */
.feature-group-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.feature-group-title {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
}

.feature-group-icon {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  border-radius: var(--radius-md);
  background: rgba(78, 205, 196, 0.15);
  color: var(--accent-mint);
  font-size: 16px;
  font-weight: 700;
  font-family: 'JetBrains Mono', monospace;
}

.feature-group-subtitle {
  font-size: 12px;
  color: var(--text-muted);
  margin-top: 2px;
}

/* Toggle Switch */
.form-switch {
  position: relative;
  display: inline-block;
  width: 44px;
  height: 24px;
}

.form-switch input {
  opacity: 0;
  width: 0;
  height: 0;
}

.switch-slider {
  position: absolute;
  cursor: pointer;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background-color: var(--border-color);
  transition: 0.3s;
  border-radius: 24px;
}

.switch-slider:before {
  position: absolute;
  content: "";
  height: 18px;
  width: 18px;
  left: 3px;
  bottom: 3px;
  background-color: white;
  transition: 0.3s;
  border-radius: 50%;
}

.form-switch input:checked + .switch-slider {
  background-color: var(--accent-mint);
}

.form-switch input:checked + .switch-slider:before {
  transform: translateX(20px);
}

/* Disabled content */
.disabled-content {
  opacity: 0.5;
  pointer-events: none;
}

.disabled-content label {
  opacity: 0.5;
}

.feature-grid label.disabled {
  opacity: 0.4;
}

.mb-md {
  margin-bottom: var(--spacing-md);
}

.mt-md {
  margin-top: var(--spacing-md);
}
</style>
