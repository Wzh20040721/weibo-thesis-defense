import { useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { DashboardOverview } from './components/DashboardOverview';
import { ConfigCenter } from './components/ConfigCenter';
import { ExperimentRunner } from './components/ExperimentRunner';
import { ResultsCenter } from './components/ResultsCenter';
import { CacheCenter } from './components/CacheCenter';
import { Bell, Search } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');

  const renderContent = () => {
    switch (activeTab) {
      case 'dashboard':
        return <DashboardOverview onNavigate={setActiveTab} />;
      case 'configs':
        return <ConfigCenter />;
      case 'experiments':
        return <ExperimentRunner />;
      case 'results':
        return <ResultsCenter />;
      case 'cache':
        return <CacheCenter />;
      default:
        return <DashboardOverview onNavigate={setActiveTab} />;
    }
  };

  const getPageTitle = () => {
    switch (activeTab) {
      case 'dashboard':
        return 'Dashboard';
      case 'configs':
        return 'Configuration Center';
      case 'experiments':
        return 'Experiment Runner';
      case 'results':
        return 'Results Center';
      case 'cache':
        return 'Cache Management';
      default:
        return 'Dashboard';
    }
  };

  return (
    <div className="size-full flex bg-[#F8FAFC]">
      <Sidebar activeTab={activeTab} onTabChange={setActiveTab} />

      <div className="flex-1 flex flex-col overflow-hidden">
        <header className="bg-white border-b border-[#E2E8F0] px-8 py-4">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-[#1E293B]">{getPageTitle()}</h1>
            </div>
            <div className="flex items-center gap-4">
              <div className="relative">
                <Search size={18} className="absolute left-3 top-1/2 -translate-y-1/2 text-[#94A3B8]" />
                <input
                  type="text"
                  placeholder="Search experiments..."
                  className="pl-10 pr-4 py-2 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg text-sm text-[#1E293B] placeholder:text-[#94A3B8] focus:outline-none focus:ring-2 focus:ring-[#6366F1] focus:border-transparent"
                />
              </div>
              <button className="p-2 hover:bg-[#F8FAFC] rounded-lg transition-colors relative">
                <Bell size={20} className="text-[#64748B]" />
                <span className="absolute top-1.5 right-1.5 w-2 h-2 bg-[#EF4444] rounded-full"></span>
              </button>
            </div>
          </div>
        </header>

        <main className="flex-1 overflow-auto p-8">
          {renderContent()}
        </main>
      </div>
    </div>
  );
}