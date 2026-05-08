import { TrendingUp, TrendingDown, Search, Filter, Download, Eye, RefreshCw } from 'lucide-react';
import { useState } from 'react';
import { ExperimentDetailModal } from './ExperimentDetailModal';

interface Result {
  id: string;
  experiment: string;
  accuracy: number;
  f1Score: number;
  precision: number;
  recall: number;
  timestamp: string;
  status: 'success' | 'warning' | 'error';
  config: {
    model: string;
    dataset: string;
    epochs: number;
    batchSize: number;
    learningRate: number;
    optimizer: string;
  };
  resultImages: string[];
}

const mockResults: Result[] = [
  {
    id: '1',
    experiment: 'binary_hot_v1',
    accuracy: 85.4,
    f1Score: 84.2,
    precision: 83.1,
    recall: 85.7,
    timestamp: '2026-04-22 14:35',
    status: 'success',
    config: {
      model: 'Logistic Regression',
      dataset: 'Weibo Dataset',
      epochs: 100,
      batchSize: 64,
      learningRate: 0.001,
      optimizer: 'Adam',
    },
    resultImages: [
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1460925895917-afdab827c52f?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1518186285589-2f7649de83e0?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
    ],
  },
  {
    id: '2',
    experiment: 'multi_class_v2',
    accuracy: 78.2,
    f1Score: 77.6,
    precision: 76.9,
    recall: 78.3,
    timestamp: '2026-04-22 09:20',
    status: 'success',
    config: {
      model: 'Random Forest',
      dataset: 'Weibo Dataset',
      epochs: 50,
      batchSize: 32,
      learningRate: 0.0005,
      optimizer: 'AdamW',
    },
    resultImages: [
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1460925895917-afdab827c52f?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1518186285589-2f7649de83e0?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
    ],
  },
  {
    id: '3',
    experiment: 'regression_popularity',
    accuracy: 82.8,
    f1Score: 81.9,
    precision: 83.2,
    recall: 80.6,
    timestamp: '2026-04-21 16:45',
    status: 'warning',
    config: {
      model: 'XGBoost',
      dataset: 'Weibo Dataset',
      epochs: 75,
      batchSize: 128,
      learningRate: 0.003,
      optimizer: 'Adam',
    },
    resultImages: [
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1460925895917-afdab827c52f?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1518186285589-2f7649de83e0?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
    ],
  },
  {
    id: '4',
    experiment: 'binary_hot_v2',
    accuracy: 86.7,
    f1Score: 85.9,
    precision: 87.2,
    recall: 84.6,
    timestamp: '2026-04-20 11:10',
    status: 'success',
    config: {
      model: 'SVM',
      dataset: 'Weibo Dataset',
      epochs: 30,
      batchSize: 16,
      learningRate: 0.001,
      optimizer: 'AdamW',
    },
    resultImages: [
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1460925895917-afdab827c52f?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1518186285589-2f7649de83e0?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
    ],
  },
  {
    id: '5',
    experiment: 'multi_class_v3',
    accuracy: 80.1,
    f1Score: 79.4,
    precision: 81.3,
    recall: 78.5,
    timestamp: '2026-04-19 08:55',
    status: 'success',
    config: {
      model: 'Gradient Boosting',
      dataset: 'Weibo Dataset',
      epochs: 200,
      batchSize: 64,
      learningRate: 0.01,
      optimizer: 'SGD',
    },
    resultImages: [
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1460925895917-afdab827c52f?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1518186285589-2f7649de83e0?w=800&h=600&fit=crop',
      'https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=800&h=600&fit=crop',
    ],
  },
];

function getStatusColor(status: string) {
  switch (status) {
    case 'success':
      return 'bg-[#10B981] text-white';
    case 'warning':
      return 'bg-[#F59E0B] text-white';
    case 'error':
      return 'bg-[#EF4444] text-white';
    default:
      return 'bg-[#E2E8F0] text-[#64748B]';
  }
}

function MetricBadge({ value, prevValue }: { value: number; prevValue?: number }) {
  const trend = prevValue ? value - prevValue : 0;
  const isPositive = trend > 0;

  return (
    <div className="flex items-center gap-1">
      <span className="text-[#1E293B]">{value.toFixed(1)}%</span>
      {prevValue && trend !== 0 && (
        <span className={`text-xs flex items-center ${isPositive ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
          {isPositive ? <TrendingUp size={12} /> : <TrendingDown size={12} />}
        </span>
      )}
    </div>
  );
}

export function ResultsCenter() {
  const [selectedExperiment, setSelectedExperiment] = useState<Result | null>(null);
  const [searchTerm, setSearchTerm] = useState('');

  const filteredResults = mockResults.filter(result => 
    result.experiment.toLowerCase().includes(searchTerm.toLowerCase())
  );

  return (
    <div>
      <div className="mb-8">
        <h2 className="text-[#1E293B] mb-2">Results Center</h2>
        <p className="text-[#64748B]">View experiment metrics and performance</p>
      </div>

      <div className="bg-white rounded-xl border border-[#E2E8F0] overflow-hidden mb-6">
        <div className="p-6 border-b border-[#E2E8F0] flex items-center justify-between">
          <div className="relative w-64">
            <Search size={18} className="absolute left-3 top-1/2 -translate-y-1/2 text-[#94A3B8]" />
            <input
              type="text"
              placeholder="Search experiments..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="pl-10 pr-4 py-2 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg text-sm text-[#1E293B] placeholder:text-[#94A3B8] focus:outline-none focus:ring-2 focus:ring-[#6366F1] focus:border-transparent"
            />
          </div>
          <div className="flex items-center gap-3">
            <button className="flex items-center gap-2 text-sm text-[#64748B] hover:text-[#1E293B] transition-colors">
              <Filter size={16} />
              Filter
            </button>
            <button className="flex items-center gap-2 text-sm text-[#64748B] hover:text-[#1E293B] transition-colors">
              <Download size={16} />
              Export
            </button>
            <button className="flex items-center gap-2 text-sm text-[#64748B] hover:text-[#1E293B] transition-colors">
              <RefreshCw size={16} />
              Refresh
            </button>
          </div>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-[#E2E8F0] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead className="bg-[#F8FAFC] border-b border-[#E2E8F0]">
              <tr>
                <th className="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                  Experiment
                </th>
                <th className="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                  Accuracy
                </th>
                <th className="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                  F1 Score
                </th>
                <th className="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                  Precision
                </th>
                <th className="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                  Recall
                </th>
                <th className="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                  Timestamp
                </th>
                <th className="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                  Status
                </th>
                <th className="px-6 py-4 text-left text-xs text-[#64748B] uppercase tracking-wider">
                  Actions
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {filteredResults.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-6 py-12 text-center text-[#64748B]">
                    No experiments found
                  </td>
                </tr>
              ) : (
                filteredResults.map((result) => (
                  <tr key={result.id} className="hover:bg-[#F8FAFC] transition-colors">
                    <td className="px-6 py-4">
                      <code className="text-sm text-[#1E293B] font-mono">{result.experiment}</code>
                    </td>
                    <td className="px-6 py-4 text-sm">
                      <MetricBadge value={result.accuracy} />
                    </td>
                    <td className="px-6 py-4 text-sm">
                      <MetricBadge value={result.f1Score} />
                    </td>
                    <td className="px-6 py-4 text-sm">
                      <MetricBadge value={result.precision} />
                    </td>
                    <td className="px-6 py-4 text-sm">
                      <MetricBadge value={result.recall} />
                    </td>
                    <td className="px-6 py-4 text-sm text-[#64748B]">{result.timestamp}</td>
                    <td className="px-6 py-4">
                      <span className={`text-xs px-2 py-1 rounded ${getStatusColor(result.status)}`}>
                        {result.status}
                      </span>
                    </td>
                    <td className="px-6 py-4">
                      <button
                        onClick={() => setSelectedExperiment(result)}
                        className="flex items-center gap-1 text-sm text-[#6366F1] hover:text-[#4f46e5] transition-colors"
                      >
                        <Eye size={14} />
                        View
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {selectedExperiment && (
        <ExperimentDetailModal
          experiment={{
            id: selectedExperiment.id,
            experiment: selectedExperiment.experiment,
            config: selectedExperiment.config,
            metrics: {
              accuracy: selectedExperiment.accuracy,
              f1Score: selectedExperiment.f1Score,
              precision: selectedExperiment.precision,
              recall: selectedExperiment.recall,
            },
            resultImages: selectedExperiment.resultImages,
          }}
          onClose={() => setSelectedExperiment(null)}
        />
      )}
    </div>
  );
}
