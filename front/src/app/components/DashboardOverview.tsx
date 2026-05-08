import { Settings, Play, FileText, Database, Plus, Eye, Trash2 } from 'lucide-react';

interface StatCardProps {
  title: string;
  value: string | number;
  icon: React.ComponentType<{ size: number; className?: string }>;
  color: string;
  onClick?: () => void;
}

function StatCard({ title, value, icon: Icon, color, onClick }: StatCardProps) {
  return (
    <div
      onClick={onClick}
      className={`bg-white rounded-xl p-6 border border-[#E2E8F0] hover:shadow-lg transition-all ${
        onClick ? 'cursor-pointer hover:-translate-y-1' : ''
      }`}
    >
      <div className="flex items-center justify-between mb-4">
        <div className={`p-3 rounded-lg ${color}`}>
          <Icon size={24} className="text-white" />
        </div>
      </div>
      <div className="text-3xl text-[#1E293B] mb-1">{value}</div>
      <div className="text-sm text-[#64748B]">{title}</div>
    </div>
  );
}

interface RecentExperiment {
  id: string;
  name: string;
  status: 'success' | 'warning' | 'error' | 'running';
  accuracy: number;
  timestamp: string;
}

const recentExperiments: RecentExperiment[] = [
  {
    id: '1',
    name: 'binary_hot_v1',
    status: 'success',
    accuracy: 85.4,
    timestamp: '2026-04-22 14:35',
  },
  {
    id: '2',
    name: 'multi_class_v2',
    status: 'success',
    accuracy: 78.2,
    timestamp: '2026-04-22 09:20',
  },
  {
    id: '3',
    name: 'regression_popularity',
    status: 'running',
    accuracy: 0,
    timestamp: '2026-04-22 08:45',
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
    case 'running':
      return 'bg-[#6366F1] text-white';
    default:
      return 'bg-[#E2E8F0] text-[#64748B]';
  }
}

interface DashboardOverviewProps {
  onNavigate: (tab: string) => void;
}

export function DashboardOverview({ onNavigate }: DashboardOverviewProps) {
  return (
    <div>
      <div className="mb-8">
        <h2 className="text-[#1E293B] mb-2">Dashboard Overview</h2>
        <p className="text-[#64748B]">Monitor your ML experiments at a glance</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
        <StatCard
          title="Available Configs"
          value={12}
          icon={Settings}
          color="bg-[#6366F1]"
          onClick={() => onNavigate('configs')}
        />
        <StatCard
          title="Running Tasks"
          value={3}
          icon={Play}
          color="bg-[#10B981]"
          onClick={() => onNavigate('experiments')}
        />
        <StatCard
          title="Total Experiments"
          value={847}
          icon={FileText}
          color="bg-[#8B5CF6]"
          onClick={() => onNavigate('results')}
        />
        <StatCard
          title="Cache Size"
          value="2.4 GB"
          icon={Database}
          color="bg-[#F59E0B]"
          onClick={() => onNavigate('cache')}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Recent Experiments */}
        <div className="lg:col-span-2">
          <div className="bg-white rounded-xl border border-[#E2E8F0] overflow-hidden">
            <div className="p-6 border-b border-[#E2E8F0] flex items-center justify-between">
              <h3 className="text-[#1E293B]">Recent Experiments</h3>
              <button 
                className="text-sm text-[#6366F1] hover:underline"
                onClick={() => onNavigate('results')}
              >
                View All
              </button>
            </div>
            <div className="p-6">
              {recentExperiments.map((experiment) => (
                <div 
                  key={experiment.id}
                  className="flex items-center justify-between py-3 border-b border-[#E2E8F0] hover:bg-[#F8FAFC] p-3 -mx-3 rounded-lg transition-colors"
                >
                  <div>
                    <div className="text-[#1E293B] font-medium">{experiment.name}</div>
                    <div className="text-xs text-[#64748B]">{experiment.timestamp}</div>
                  </div>
                  <div className="flex items-center gap-4">
                    {experiment.status === 'running' ? (
                      <div className="text-sm text-[#6366F1]">Running...</div>
                    ) : (
                      <div className="text-sm text-[#1E293B]">{experiment.accuracy.toFixed(1)}% accuracy</div>
                    )}
                    <span className={`text-xs px-2 py-1 rounded ${getStatusColor(experiment.status)}`}>
                      {experiment.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Quick Actions */}
        <div>
          <div className="bg-white rounded-xl border border-[#E2E8F0] overflow-hidden">
            <div className="p-6 border-b border-[#E2E8F0]">
              <h3 className="text-[#1E293B]">Quick Actions</h3>
            </div>
            <div className="p-6 grid grid-cols-2 gap-4">
              <div 
                className="flex flex-col items-center justify-center p-4 bg-[#F8FAFC] rounded-lg hover:bg-[#E2E8F0] transition-colors cursor-pointer"
                onClick={() => onNavigate('configs')}
              >
                <div className="p-3 bg-[#6366F1] bg-opacity-10 rounded-lg mb-2">
                  <Settings size={20} className="text-[#6366F1]" />
                </div>
                <div className="text-sm font-medium text-[#1E293B]">New Config</div>
              </div>
              <div 
                className="flex flex-col items-center justify-center p-4 bg-[#F8FAFC] rounded-lg hover:bg-[#E2E8F0] transition-colors cursor-pointer"
                onClick={() => onNavigate('experiments')}
              >
                <div className="p-3 bg-[#10B981] bg-opacity-10 rounded-lg mb-2">
                  <Play size={20} className="text-[#10B981]" />
                </div>
                <div className="text-sm font-medium text-[#1E293B]">Start Experiment</div>
              </div>
              <div 
                className="flex flex-col items-center justify-center p-4 bg-[#F8FAFC] rounded-lg hover:bg-[#E2E8F0] transition-colors cursor-pointer"
                onClick={() => onNavigate('results')}
              >
                <div className="p-3 bg-[#8B5CF6] bg-opacity-10 rounded-lg mb-2">
                  <Eye size={20} className="text-[#8B5CF6]" />
                </div>
                <div className="text-sm font-medium text-[#1E293B]">View Results</div>
              </div>
              <div 
                className="flex flex-col items-center justify-center p-4 bg-[#F8FAFC] rounded-lg hover:bg-[#E2E8F0] transition-colors cursor-pointer"
                onClick={() => onNavigate('cache')}
              >
                <div className="p-3 bg-[#F59E0B] bg-opacity-10 rounded-lg mb-2">
                  <Trash2 size={20} className="text-[#F59E0B]" />
                </div>
                <div className="text-sm font-medium text-[#1E293B]">Clear Cache</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
