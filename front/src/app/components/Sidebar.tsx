import { LayoutDashboard, Settings, Play, BarChart3, Database } from 'lucide-react';

interface SidebarProps {
  activeTab: string;
  onTabChange: (tab: string) => void;
}

export function Sidebar({ activeTab, onTabChange }: SidebarProps) {
  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'configs', label: 'Configs', icon: Settings },
    { id: 'experiments', label: 'Experiments', icon: Play },
    { id: 'results', label: 'Results', icon: BarChart3 },
    { id: 'cache', label: 'Cache', icon: Database },
  ];

  return (
    <div className="w-64 h-full bg-white border-r border-[#E2E8F0] flex flex-col">
      <div className="p-6 border-b border-[#E2E8F0]">
        <h1 className="text-[#1E293B]">ML Control</h1>
      </div>
      <nav className="flex-1 p-4">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onTabChange(item.id)}
              className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg mb-1 transition-all ${
                isActive
                  ? 'bg-[#6366F1] text-white'
                  : 'text-[#64748B] hover:bg-[#F8FAFC] hover:text-[#1E293B]'
              }`}
            >
              <Icon size={20} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>
    </div>
  );
}
