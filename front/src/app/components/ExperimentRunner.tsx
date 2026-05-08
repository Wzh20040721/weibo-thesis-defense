import { CheckCircle2, Circle, Loader2 } from 'lucide-react';
import { useState, useEffect } from 'react';

interface Phase {
  id: string;
  name: string;
  status: 'completed' | 'running' | 'pending';
}

export function ExperimentRunner() {
  const [phases, setPhases] = useState<Phase[]>([
    { id: '1', name: 'Data Loading', status: 'completed' },
    { id: '2', name: 'Preprocessing', status: 'completed' },
    { id: '3', name: 'Model Training', status: 'running' },
    { id: '4', name: 'Validation', status: 'pending' },
    { id: '5', name: 'Evaluation', status: 'pending' },
  ]);

  const [progress, setProgress] = useState(67);

  useEffect(() => {
    const interval = setInterval(() => {
      setProgress((prev) => {
        if (prev >= 100) return 0;
        return prev + 0.5;
      });
    }, 100);

    return () => clearInterval(interval);
  }, []);

  return (
    <div>
      <div className="mb-8">
        <h2 className="text-[#1E293B] mb-2">Experiment Runner</h2>
        <p className="text-[#64748B]">Real-time progress tracking</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-[#E2E8F0] p-6">
          <h3 className="text-[#1E293B] mb-6">Current Experiment</h3>
          <div className="space-y-4 mb-6">
            <div className="flex justify-between text-sm">
              <span className="text-[#64748B]">Config:</span>
              <code className="text-[#1E293B] bg-[#F8FAFC] px-2 py-1 rounded">resnet50_imagenet</code>
            </div>
            <div className="flex justify-between text-sm">
              <span className="text-[#64748B]">Status:</span>
              <span className="text-[#10B981]">Training</span>
            </div>
            <div className="flex justify-between text-sm">
              <span className="text-[#64748B]">Epoch:</span>
              <span className="text-[#1E293B]">67/100</span>
            </div>
          </div>

          <div className="mb-2 flex justify-between text-sm">
            <span className="text-[#64748B]">Progress</span>
            <span className="text-[#1E293B]">{Math.floor(progress)}%</span>
          </div>
          <div className="h-2 bg-[#F8FAFC] rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-[#6366F1] to-[#8B5CF6] transition-all duration-300 ease-out"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>

        <div className="bg-white rounded-xl border border-[#E2E8F0] p-6">
          <h3 className="text-[#1E293B] mb-6">Pipeline Phases</h3>
          <div className="space-y-4">
            {phases.map((phase) => (
              <div key={phase.id} className="flex items-center gap-3">
                {phase.status === 'completed' && (
                  <CheckCircle2 size={20} className="text-[#10B981]" />
                )}
                {phase.status === 'running' && (
                  <Loader2 size={20} className="text-[#6366F1] animate-spin" />
                )}
                {phase.status === 'pending' && (
                  <Circle size={20} className="text-[#E2E8F0]" />
                )}
                <span
                  className={
                    phase.status === 'completed'
                      ? 'text-[#1E293B]'
                      : phase.status === 'running'
                      ? 'text-[#6366F1]'
                      : 'text-[#94A3B8]'
                  }
                >
                  {phase.name}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
