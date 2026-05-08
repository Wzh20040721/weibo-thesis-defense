import { Trash2, HardDrive } from 'lucide-react';
import { useState } from 'react';

interface CacheItem {
  id: string;
  name: string;
  size: string;
  lastAccessed: string;
  type: string;
}

const mockCacheItems: CacheItem[] = [
  { id: '1', name: 'imagenet_train_batch_1-50', size: '1.2 GB', lastAccessed: '2h ago', type: 'Dataset' },
  { id: '2', name: 'resnet50_checkpoint_epoch_67', size: '450 MB', lastAccessed: '30m ago', type: 'Model' },
  { id: '3', name: 'bert_tokenizer_cache', size: '180 MB', lastAccessed: '1d ago', type: 'Tokenizer' },
  { id: '4', name: 'preprocessed_cifar100', size: '340 MB', lastAccessed: '3d ago', type: 'Dataset' },
  { id: '5', name: 'vit_weights_pretrained', size: '280 MB', lastAccessed: '5d ago', type: 'Model' },
];

function getCacheTypeColor(type: string) {
  switch (type) {
    case 'Dataset':
      return 'bg-[#6366F1] text-white';
    case 'Model':
      return 'bg-[#8B5CF6] text-white';
    case 'Tokenizer':
      return 'bg-[#10B981] text-white';
    default:
      return 'bg-[#E2E8F0] text-[#64748B]';
  }
}

export function CacheCenter() {
  const [items, setItems] = useState(mockCacheItems);
  const [deleting, setDeleting] = useState<Set<string>>(new Set());

  const handleDelete = (id: string) => {
    setDeleting(prev => new Set(prev).add(id));
    setTimeout(() => {
      setItems(prev => prev.filter(item => item.id !== id));
      setDeleting(prev => {
        const next = new Set(prev);
        next.delete(id);
        return next;
      });
    }, 500);
  };

  const handleClearAll = () => {
    if (window.confirm('Are you sure you want to clear all cache?')) {
      setItems([]);
    }
  };

  const totalSize = '2.4 GB';

  return (
    <div>
      <div className="mb-8 flex items-center justify-between">
        <div>
          <h2 className="text-[#1E293B] mb-2">Cache Center</h2>
          <p className="text-[#64748B]">Manage cached data and models</p>
        </div>
        <button
          onClick={handleClearAll}
          className="flex items-center gap-2 px-4 py-2 bg-[#EF4444] text-white rounded-lg hover:bg-[#DC2626] hover:shadow-lg hover:-translate-y-0.5 transition-all"
        >
          <Trash2 size={16} />
          Clear All Cache
        </button>
      </div>

      <div className="bg-white rounded-xl border border-[#E2E8F0] mb-6 p-6">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-4">
            <div className="p-3 bg-[#F8FAFC] rounded-lg">
              <HardDrive size={24} className="text-[#6366F1]" />
            </div>
            <div>
              <div className="text-sm text-[#64748B] mb-1">Total Cache Size</div>
              <div className="text-2xl text-[#1E293B]">{totalSize}</div>
            </div>
          </div>
          <div className="text-sm text-[#64748B]">{items.length} items cached</div>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-[#E2E8F0]">
        <div className="p-6 border-b border-[#E2E8F0]">
          <h3 className="text-[#1E293B]">Cached Items</h3>
        </div>
        <div className="divide-y divide-[#E2E8F0]">
          {items.map((item) => {
            const isDeleting = deleting.has(item.id);
            return (
              <div
                key={item.id}
                className={`p-6 hover:bg-[#F8FAFC] transition-all ${isDeleting ? 'opacity-50' : ''}`}
              >
                <div className="flex items-center justify-between">
                  <div className="flex-1">
                    <div className="flex items-center gap-3 mb-2">
                      <code className="text-[#1E293B] bg-[#F8FAFC] px-2 py-1 rounded">
                        {item.name}
                      </code>
                      <span className={`text-xs px-2 py-1 rounded ${getCacheTypeColor(item.type)}`}>
                        {item.type}
                      </span>
                    </div>
                    <div className="flex gap-4 text-sm text-[#64748B]">
                      <span>Size: {item.size}</span>
                      <span>Last accessed: {item.lastAccessed}</span>
                    </div>
                  </div>
                  <button
                    onClick={() => handleDelete(item.id)}
                    disabled={isDeleting}
                    className="p-2 text-[#EF4444] hover:bg-[#FEE2E2] rounded-lg transition-colors disabled:opacity-50"
                  >
                    <Trash2 size={18} />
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
