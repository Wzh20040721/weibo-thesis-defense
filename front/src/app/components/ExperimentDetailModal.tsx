import { X, Code, Image as ImageIcon } from 'lucide-react';

interface ExperimentDetail {
  id: string;
  experiment: string;
  config: {
    model: string;
    dataset: string;
    epochs: number;
    batchSize: number;
    learningRate: number;
    optimizer: string;
  };
  metrics: {
    accuracy: number;
    f1Score: number;
    precision: number;
    recall: number;
  };
  resultImages: string[];
}

interface ExperimentDetailModalProps {
  experiment: ExperimentDetail;
  onClose: () => void;
}

export function ExperimentDetailModal({ experiment, onClose }: ExperimentDetailModalProps) {
  return (
    <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4">
      <div className="bg-white rounded-xl max-w-4xl w-full max-h-[90vh] overflow-hidden flex flex-col">
        <div className="p-6 border-b border-[#E2E8F0] flex items-center justify-between">
          <div>
            <h2 className="text-[#1E293B] mb-1">Experiment Details</h2>
            <code className="text-sm text-[#6366F1] bg-[#F8FAFC] px-2 py-1 rounded">
              {experiment.experiment}
            </code>
          </div>
          <button
            onClick={onClose}
            className="p-2 hover:bg-[#F8FAFC] rounded-lg transition-colors"
          >
            <X size={20} className="text-[#64748B]" />
          </button>
        </div>

        <div className="flex-1 overflow-auto p-6">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
            <div className="bg-[#F8FAFC] rounded-lg p-6">
              <div className="flex items-center gap-2 mb-4">
                <Code size={18} className="text-[#6366F1]" />
                <h3 className="text-[#1E293B]">Configuration</h3>
              </div>
              <div className="space-y-3">
                <div className="flex justify-between">
                  <span className="text-[#64748B] text-sm">Model</span>
                  <span className="text-[#1E293B] text-sm">{experiment.config.model}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#64748B] text-sm">Dataset</span>
                  <span className="text-[#1E293B] text-sm">{experiment.config.dataset}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#64748B] text-sm">Epochs</span>
                  <span className="text-[#1E293B] text-sm">{experiment.config.epochs}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#64748B] text-sm">Batch Size</span>
                  <span className="text-[#1E293B] text-sm">{experiment.config.batchSize}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#64748B] text-sm">Learning Rate</span>
                  <span className="text-[#1E293B] text-sm">{experiment.config.learningRate}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#64748B] text-sm">Optimizer</span>
                  <span className="text-[#1E293B] text-sm">{experiment.config.optimizer}</span>
                </div>
              </div>
            </div>

            <div className="bg-[#F8FAFC] rounded-lg p-6">
              <div className="flex items-center gap-2 mb-4">
                <ImageIcon size={18} className="text-[#6366F1]" />
                <h3 className="text-[#1E293B]">Metrics Summary</h3>
              </div>
              <div className="space-y-3">
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-[#64748B] text-sm">Accuracy</span>
                    <span className="text-[#1E293B] text-sm">{experiment.metrics.accuracy.toFixed(1)}%</span>
                  </div>
                  <div className="h-2 bg-white rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#10B981]"
                      style={{ width: `${experiment.metrics.accuracy}%` }}
                    />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-[#64748B] text-sm">F1 Score</span>
                    <span className="text-[#1E293B] text-sm">{experiment.metrics.f1Score.toFixed(1)}%</span>
                  </div>
                  <div className="h-2 bg-white rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#6366F1]"
                      style={{ width: `${experiment.metrics.f1Score}%` }}
                    />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-[#64748B] text-sm">Precision</span>
                    <span className="text-[#1E293B] text-sm">{experiment.metrics.precision.toFixed(1)}%</span>
                  </div>
                  <div className="h-2 bg-white rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#8B5CF6]"
                      style={{ width: `${experiment.metrics.precision}%` }}
                    />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-[#64748B] text-sm">Recall</span>
                    <span className="text-[#1E293B] text-sm">{experiment.metrics.recall.toFixed(1)}%</span>
                  </div>
                  <div className="h-2 bg-white rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#F59E0B]"
                      style={{ width: `${experiment.metrics.recall}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div>
            <h3 className="text-[#1E293B] mb-4">Result Visualizations</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {experiment.resultImages.map((image, index) => (
                <div
                  key={index}
                  className="bg-[#F8FAFC] rounded-lg p-4 border border-[#E2E8F0] hover:border-[#6366F1] transition-colors"
                >
                  <img
                    src={image}
                    alt={`Result ${index + 1}`}
                    className="w-full rounded-lg"
                  />
                  <p className="text-xs text-[#64748B] mt-2 text-center">
                    {index === 0 && 'Training Loss Curve'}
                    {index === 1 && 'Accuracy Over Epochs'}
                    {index === 2 && 'Confusion Matrix'}
                    {index === 3 && 'ROC Curve'}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
