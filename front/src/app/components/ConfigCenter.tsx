import { Play, Settings } from 'lucide-react';
import { useState } from 'react';

interface Config {
  id: string;
  name: string;
  model: string;
  dataset: string;
  lastRun: string;
}

const mockConfigs: Config[] = [
  { id: '1', name: 'resnet50_imagenet', model: 'ResNet-50', dataset: 'ImageNet', lastRun: '2h ago' },
  { id: '2', name: 'bert_base_squad', model: 'BERT-Base', dataset: 'SQuAD v2', lastRun: '5h ago' },
  { id: '3', name: 'vit_large_cifar', model: 'ViT-Large', dataset: 'CIFAR-100', lastRun: '1d ago' },
  { id: '4', name: 'gpt2_medium_wikitext', model: 'GPT-2 Medium', dataset: 'WikiText-103', lastRun: '2d ago' },
  { id: '5', name: 'yolov8_coco', model: 'YOLOv8', dataset: 'COCO', lastRun: '3d ago' },
  { id: '6', name: 'efficientnet_b7', model: 'EfficientNet-B7', dataset: 'ImageNet', lastRun: '4d ago' },
];

export function ConfigCenter() {
  const [runningConfigs, setRunningConfigs] = useState<Set<string>>(new Set());

  const handleRunConfig = (configId: string) => {
    setRunningConfigs(prev => new Set(prev).add(configId));
    setTimeout(() => {
      setRunningConfigs(prev => {
        const next = new Set(prev);
        next.delete(configId);
        return next;
      });
    }, 3000);
  };

  return (
    <div>
      <div className="mb-8">
        <h2 className="text-[#1E293B] mb-2">Configuration Center</h2>
        <p className="text-[#64748B]">Manage and run experiment configurations</p>
      </div>

      <div className="bg-white rounded-xl border border-[#E2E8F0]">
        <div className="p-6 border-b border-[#E2E8F0]">
          <div className="flex items-center gap-2">
            <Settings size={20} className="text-[#6366F1]" />
            <h3 className="text-[#1E293B]">Experiment Configs</h3>
          </div>
        </div>
        <div className="divide-y divide-[#E2E8F0]">
          {mockConfigs.map((config) => {
            const isRunning = runningConfigs.has(config.id);
            return (
              <div
                key={config.id}
                className="p-6 hover:bg-[#F8FAFC] transition-colors"
              >
                <div className="flex items-center justify-between">
                  <div className="flex-1">
                    <div className="flex items-center gap-2 mb-2">
                      <code className="text-[#1E293B] bg-[#F8FAFC] px-2 py-1 rounded">{config.name}</code>
                      {isRunning && (
                        <span className="text-xs bg-[#10B981] text-white px-2 py-1 rounded">Running</span>
                      )}
                    </div>
                    <div className="flex gap-4 text-sm text-[#64748B]">
                      <span>Model: {config.model}</span>
                      <span>Dataset: {config.dataset}</span>
                      <span>Last run: {config.lastRun}</span>
                    </div>
                  </div>
                  <button
                    onClick={() => handleRunConfig(config.id)}
                    disabled={isRunning}
                    className={`flex items-center gap-2 px-4 py-2 rounded-lg transition-all ${
                      isRunning
                        ? 'bg-[#E2E8F0] text-[#94A3B8] cursor-not-allowed'
                        : 'bg-[#6366F1] text-white hover:bg-[#5558E3] hover:shadow-lg hover:-translate-y-0.5'
                    }`}
                  >
                    <Play size={16} />
                    {isRunning ? 'Running...' : 'Start'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
