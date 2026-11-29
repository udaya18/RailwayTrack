import { Menu, Cpu, CheckCircle2 } from 'lucide-react';

const PAGE_TITLES = {
  home: {
    title: 'Home',
    subtitle: 'Overview of Single-Layer Perceptron, AND Gate, OR Gate, and Multi-Layer Perceptron (XOR)',
  },
  perceptron: {
    title: 'Perceptron',
    subtitle: 'Single-layer perceptron architecture, weighted sum, bias, and step activation function',
  },
  'and-gate': {
    title: 'AND Gate',
    subtitle: 'Single-layer perceptron implementation (D:\\Project\\Perceptron\\AND.py) and truth table',
  },
  'or-gate': {
    title: 'OR Gate',
    subtitle: 'Single-layer perceptron implementation (D:\\Project\\Perceptron\\OR.py) and truth table',
  },
  'mlp-xor': {
    title: 'MLP XOR',
    subtitle: 'Multi-Layer Perceptron architecture (D:\\Project\\MLP_XOR.py) solving non-linear XOR',
  },
};

export default function Navbar({ activePage, onToggleSidebar }) {
  const info = PAGE_TITLES[activePage] || PAGE_TITLES.home;

  return (
    <header className="top-navbar">
      <div className="navbar-left">
        <button
          type="button"
          className="menu-toggle-btn"
          onClick={onToggleSidebar}
          aria-label="Open navigation menu"
        >
          <Menu size={20} />
        </button>
        <div>
          <h1 className="navbar-title">{info.title}</h1>
          <p className="navbar-subtitle">{info.subtitle}</p>
        </div>
      </div>

      <div className="navbar-right">
        <div className="navbar-pill">
          <Cpu size={15} />
          <span>Python 3.13</span>
        </div>
        <div className="navbar-pill navbar-pill-accent">
          <CheckCircle2 size={15} />
          <span>100% Gate Accuracy</span>
        </div>
      </div>
    </header>
  );
}
