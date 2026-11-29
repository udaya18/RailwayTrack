import {
  Home,
  Cpu,
  GitCommitHorizontal,
  GitBranch,
  Network,
  X,
} from 'lucide-react';

const NAV_ITEMS = [
  { id: 'home', label: 'Home', icon: Home },
  { id: 'perceptron', label: 'Perceptron', icon: Cpu },
  { id: 'and-gate', label: 'AND Gate', icon: GitCommitHorizontal },
  { id: 'or-gate', label: 'OR Gate', icon: GitBranch },
  { id: 'mlp-xor', label: 'MLP XOR', icon: Network },
];

export default function Sidebar({ activePage, onNavigate, isOpen, onClose }) {
  return (
    <>
      {isOpen && (
        <div
          className="sidebar-backdrop"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside className={`sidebar ${isOpen ? 'open' : ''}`} aria-label="Main navigation">
        <div className="sidebar-brand">
          <div className="brand-icon-wrap">
            <Network size={22} />
          </div>
          <div className="brand-text">
            <span className="brand-title">NeuralLogic</span>
            <span className="brand-subtitle">Perceptron &amp; MLP</span>
          </div>
          <button
            type="button"
            className="sidebar-close-btn"
            onClick={onClose}
            aria-label="Close navigation menu"
          >
            <X size={18} />
          </button>
        </div>

        <div className="sidebar-section-label">Navigation</div>
        <nav className="sidebar-nav">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`sidebar-link ${isActive ? 'active' : ''}`}
                onClick={() => {
                  onNavigate(item.id);
                  onClose();
                }}
              >
                <Icon size={18} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-meta-card">
            <span className="meta-label">Neural Modules</span>
            <span className="meta-value">Perceptron &amp; MLP XOR</span>
            <span className="meta-sub">AND · OR · XOR Gates</span>
          </div>
        </div>
      </aside>
    </>
  );
}
