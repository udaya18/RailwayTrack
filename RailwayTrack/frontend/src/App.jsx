import { useState } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import {
  Cpu,
  GitCommitHorizontal,
  GitBranch,
  Network,
  ArrowRight,
  CheckCircle2,
  Target,
} from 'lucide-react';
import Sidebar from './components/Sidebar.jsx';
import Navbar from './components/Navbar.jsx';
import StatCard from './components/StatCard.jsx';
import ChartCard from './components/ChartCard.jsx';
import { PerceptronDiagram, MlpXorDiagram } from './components/NetworkDiagram.jsx';
import { AND_GATE_DATA, OR_GATE_DATA, MLP_XOR_DATA } from './data/neuralNetsData.js';
import './App.css';

const HOME_CARDS = [
  {
    id: 'perceptron',
    title: 'Perceptron',
    description:
      'Single-layer artificial neuron using weighted inputs, bias, linear combination z, and a step activation function.',
    icon: Cpu,
  },
  {
    id: 'and-gate',
    title: 'AND Gate',
    description:
      'Linearly separable binary AND logic implemented in Python (AND.py) with W1=1, W2=1, Bias=-1.5.',
    icon: GitCommitHorizontal,
  },
  {
    id: 'or-gate',
    title: 'OR Gate',
    description:
      'Linearly separable binary OR logic implemented in Python (OR.py) with W1=1, W2=1, Bias=-0.5.',
    icon: GitBranch,
  },
  {
    id: 'mlp-xor',
    title: 'MLP XOR',
    description:
      'Multi-Layer Perceptron (MLP_XOR.py) combining hidden OR and AND neurons to solve non-linear XOR.',
    icon: Network,
  },
];

export default function App() {
  const [activePage, setActivePage] = useState('home');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className="app-layout">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="main-workspace">
        <Navbar
          activePage={activePage}
          onToggleSidebar={() => setSidebarOpen((prev) => !prev)}
        />

        <main className="page-content">
          {/* Header Banner */}
          <section className="rail-banner" aria-label="Deep Learning Dashboard Banner">
            <div className="rail-banner-content">
              <h2>Neural Network Logic Gates &amp; Multi-Layer Perceptron</h2>
              <p>
                Interactive dashboard presenting Single-Layer Perceptrons, AND Gate, OR Gate, and
                Multi-Layer Perceptron (XOR) with actual Python implementations and outputs.
              </p>
            </div>
            <div className="rail-banner-badge">
              <Network size={18} />
              <span>5 Modules · Actual Python Outputs</span>
            </div>
          </section>

          {/* PAGE 1: HOME */}
          {activePage === 'home' && (
            <section className="home-cards-grid" aria-label="Project Modules">
              {HOME_CARDS.map((card) => {
                const Icon = card.icon;
                return (
                  <button
                    key={card.id}
                    type="button"
                    className="home-feature-card"
                    onClick={() => setActivePage(card.id)}
                  >
                    <div className="home-feature-icon">
                      <Icon size={22} />
                    </div>
                    <h3 className="home-feature-title">{card.title}</h3>
                    <p className="home-feature-desc">{card.description}</p>
                    <span className="home-feature-link">
                      View Details <ArrowRight size={15} />
                    </span>
                  </button>
                );
              })}
            </section>
          )}

          {/* PAGE 2: PERCEPTRON */}
          {activePage === 'perceptron' && (
            <>
              <section className="stats-grid" aria-label="Perceptron Core Components">
                <StatCard title="Inputs" value="x1, x2" subtitle="Binary inputs ∈ {0, 1}" icon={Cpu} tone="blue" />
                <StatCard title="Weights" value="W1 = 1, W2 = 1" subtitle="Equal input weights" icon={GitCommitHorizontal} tone="indigo" />
                <StatCard title="Bias" value="-1.5 / -0.5" subtitle="AND (-1.5) & OR (-0.5)" icon={GitBranch} tone="sky" />
                <StatCard title="Activation" value="Step(z)" subtitle="1 if z > 0 else 0" icon={Target} tone="green" />
              </section>

              <section className="charts-grid">
                <ChartCard
                  title="Perceptron Architecture"
                  subtitle="Weighted sum followed by a threshold step activation function"
                >
                  <div className="formula-box" style={{ marginBlockEnd: '0.85rem' }}>
                    z = (W1 × x1) + (W2 × x2) + BIAS &nbsp;→&nbsp; y = 1 if z &gt; 0 else 0
                  </div>
                  <p style={{ margin: '0 0 0.85rem', color: '#475569', fontSize: '0.9rem' }}>
                    A single-layer perceptron computes a linear combination <strong>z</strong> of its inputs
                    (<strong>x1</strong>, <strong>x2</strong>) multiplied by weights (<strong>W1</strong>, <strong>W2</strong>)
                    plus a <strong>bias</strong> term, then applies the binary step function to produce output <strong>0</strong> or <strong>1</strong>.
                  </p>
                  <PerceptronDiagram
                    title="Single-Layer Perceptron"
                    w1={1}
                    w2={1}
                    bias="b"
                    outputLabel="y = step(z)"
                  />
                </ChartCard>

                <ChartCard
                  title="Actual Perceptron Program Outputs"
                  subtitle="Captured directly from D:\Project\Perceptron\AND.py and OR.py"
                >
                  <h3 style={{ margin: '0 0 0.4rem', fontSize: '0.9rem', color: '#0f172a' }}>
                    AND.py Output (BIAS = -1.5)
                  </h3>
                  <pre className="terminal-block" style={{ marginBlockEnd: '1rem' }}>
                    {AND_GATE_DATA.terminalOutput}
                  </pre>

                  <h3 style={{ margin: '0 0 0.4rem', fontSize: '0.9rem', color: '#0f172a' }}>
                    OR.py Output (BIAS = -0.5)
                  </h3>
                  <pre className="terminal-block">
                    {OR_GATE_DATA.terminalOutput}
                  </pre>
                </ChartCard>
              </section>
            </>
          )}

          {/* PAGE 3: AND GATE */}
          {activePage === 'and-gate' && (
            <>
              <section className="stats-grid">
                <StatCard title="Weights" value="W1=1, W2=1" subtitle="From AND.py" icon={Cpu} tone="blue" />
                <StatCard title="Bias" value="-1.5" subtitle="Threshold shift" icon={GitCommitHorizontal} tone="indigo" />
                <StatCard title="Predictions" value="4 / 4" subtitle="All binary pairs tested" icon={CheckCircle2} tone="sky" />
                <StatCard title="Accuracy" value={AND_GATE_DATA.accuracy} subtitle="Matches AND truth table" icon={Target} tone="green" />
              </section>

              <section className="charts-grid">
                <ChartCard
                  title="AND Gate Neural Network Diagram"
                  subtitle="Single-layer perceptron with W1=1, W2=1, BIAS=-1.5"
                >
                  <PerceptronDiagram
                    title="AND Gate Perceptron"
                    w1={AND_GATE_DATA.weights.w1}
                    w2={AND_GATE_DATA.weights.w2}
                    bias={AND_GATE_DATA.weights.bias}
                    outputLabel="AND"
                  />
                </ChartCard>

                <ChartCard
                  title="AND Gate Truth Table & Predictions"
                  subtitle="Expected truth table vs. actual perceptron output from AND.py"
                >
                  <div tabindex="0" role="region" aria-label="AND Gate truth table" className="table-wrapper">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>x1</th>
                          <th>x2</th>
                          <th>Weighted Sum (z)</th>
                          <th>Expected</th>
                          <th>Predicted</th>
                          <th>Match</th>
                        </tr>
                      </thead>
                      <tbody>
                        {AND_GATE_DATA.rows.map((r) => (
                          <tr key={`${r.x1}-${r.x2}`}>
                            <th>{r.x1}</th>
                            <td>{r.x2}</td>
                            <td>{r.z.toFixed(1)}</td>
                            <td>{r.expected}</td>
                            <td>{r.predicted}</td>
                            <td><span className="pill pill-green">Correct</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </ChartCard>

                <ChartCard
                  title="Python Implementation (AND.py)"
                  subtitle={AND_GATE_DATA.filePath}
                >
                  <pre className="code-block">{AND_GATE_DATA.code}</pre>
                </ChartCard>

                <ChartCard
                  title="Actual Python Terminal Output"
                  subtitle="Executed with Python 3.13"
                >
                  <pre className="terminal-block">{AND_GATE_DATA.terminalOutput}</pre>
                </ChartCard>
              </section>
            </>
          )}

          {/* PAGE 4: OR GATE */}
          {activePage === 'or-gate' && (
            <>
              <section className="stats-grid">
                <StatCard title="Weights" value="W1=1, W2=1" subtitle="From OR.py" icon={Cpu} tone="blue" />
                <StatCard title="Bias" value="-0.5" subtitle="Threshold shift" icon={GitBranch} tone="indigo" />
                <StatCard title="Predictions" value="4 / 4" subtitle="All binary pairs tested" icon={CheckCircle2} tone="sky" />
                <StatCard title="Accuracy" value={OR_GATE_DATA.accuracy} subtitle="Matches OR truth table" icon={Target} tone="green" />
              </section>

              <section className="charts-grid">
                <ChartCard
                  title="OR Gate Neural Network Diagram"
                  subtitle="Single-layer perceptron with W1=1, W2=1, BIAS=-0.5"
                >
                  <PerceptronDiagram
                    title="OR Gate Perceptron"
                    w1={OR_GATE_DATA.weights.w1}
                    w2={OR_GATE_DATA.weights.w2}
                    bias={OR_GATE_DATA.weights.bias}
                    outputLabel="OR"
                  />
                </ChartCard>

                <ChartCard
                  title="OR Gate Truth Table & Predictions"
                  subtitle="Expected truth table vs. actual perceptron output from OR.py"
                >
                  <div tabindex="0" role="region" aria-label="OR Gate truth table" className="table-wrapper">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>x1</th>
                          <th>x2</th>
                          <th>Weighted Sum (z)</th>
                          <th>Expected</th>
                          <th>Predicted</th>
                          <th>Match</th>
                        </tr>
                      </thead>
                      <tbody>
                        {OR_GATE_DATA.rows.map((r) => (
                          <tr key={`${r.x1}-${r.x2}`}>
                            <th>{r.x1}</th>
                            <td>{r.x2}</td>
                            <td>{r.z.toFixed(1)}</td>
                            <td>{r.expected}</td>
                            <td>{r.predicted}</td>
                            <td><span className="pill pill-green">Correct</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </ChartCard>

                <ChartCard
                  title="Python Implementation (OR.py)"
                  subtitle={OR_GATE_DATA.filePath}
                >
                  <pre className="code-block">{OR_GATE_DATA.code}</pre>
                </ChartCard>

                <ChartCard
                  title="Actual Python Terminal Output"
                  subtitle="Executed with Python 3.13"
                >
                  <pre className="terminal-block">{OR_GATE_DATA.terminalOutput}</pre>
                </ChartCard>
              </section>
            </>
          )}

          {/* PAGE 5: MLP XOR */}
          {activePage === 'mlp-xor' && (
            <>
              <section className="stats-grid">
                <StatCard title="Input Layer" value="2 Neurons" subtitle="x1, x2" icon={Cpu} tone="blue" />
                <StatCard title="Hidden Layer" value="2 Neurons" subtitle="A (OR) & B (AND)" icon={Network} tone="indigo" />
                <StatCard title="Output Layer" value="1 Neuron" subtitle="Y (XOR = W3·A + W4·B)" icon={GitBranch} tone="sky" />
                <StatCard title="Accuracy" value={MLP_XOR_DATA.accuracy} subtitle="0 squared error (4/4)" icon={Target} tone="green" />
              </section>

              <section className="charts-grid">
                <ChartCard
                  title="Multi-Layer Perceptron (MLP) Architecture"
                  subtitle="Input Layer (x1, x2) → Hidden Layer (OR, AND) → Output Layer (XOR)"
                  fullWidth
                >
                  <MlpXorDiagram />
                </ChartCard>

                <ChartCard
                  title="XOR Truth Table & Forward Propagation"
                  subtitle="Exact step-by-step hidden & output activations computed by MLP_XOR.py"
                >
                  <div tabindex="0" role="region" aria-label="XOR forward propagation table" className="table-wrapper">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Input</th>
                          <th>z1 / A (OR)</th>
                          <th>z2 / B (AND)</th>
                          <th>z3 (XOR)</th>
                          <th>Expected</th>
                          <th>Predicted (Y)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {MLP_XOR_DATA.rows.map((r) => (
                          <tr key={r.input}>
                            <th>{r.input}</th>
                            <td>{r.z1.toFixed(1)} → {r.A}</td>
                            <td>{r.z2.toFixed(1)} → {r.B}</td>
                            <td>{r.z3.toFixed(1)}</td>
                            <td>{r.expected}</td>
                            <td><span className="pill pill-green">{r.predicted}</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </ChartCard>

                <ChartCard
                  title="Forward Activation & Loss Graph"
                  subtitle="Linear pre-activations (z1, z2, z3) and actual squared error (0) across all 4 XOR inputs"
                >
                  <div className="chart-box">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={MLP_XOR_DATA.rows}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="input" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="z1" name="Hidden z1 (OR)" stroke="#2563eb" strokeWidth={2.5} />
                        <Line type="monotone" dataKey="z2" name="Hidden z2 (AND)" stroke="#4f46e5" strokeWidth={2.5} />
                        <Line type="monotone" dataKey="z3" name="Output z3 (XOR)" stroke="#059669" strokeWidth={2.5} />
                        <Line type="monotone" dataKey="squaredError" name="Squared Error Loss" stroke="#dc2626" strokeWidth={2.5} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </ChartCard>

                <ChartCard
                  title="Backpropagation & Loss Notes"
                  subtitle="Relationship between analytical weights in MLP_XOR.py and gradient-based backpropagation"
                >
                  <div className="formula-box" style={{ marginBlockEnd: '0.85rem' }}>
                    Loss L = (Y_expected − Y_predicted)² = 0 for all 4 inputs
                  </div>
                  <p style={{ margin: '0 0 0.75rem', color: '#475569', fontSize: '0.88rem' }}>
                    In a trainable MLP with differentiable activations (e.g., Sigmoid), backpropagation applies
                    the chain rule (<strong>∂L/∂W3</strong>, <strong>∂L/∂W4</strong>, then <strong>∂L/∂W1</strong>, <strong>∂L/∂W2</strong>)
                    to minimize loss across epochs.
                  </p>
                  <p style={{ margin: 0, color: '#475569', fontSize: '0.88rem' }}>
                    Your existing <strong>MLP_XOR.py</strong> uses exact analytical weights (<strong>W1=1, W2=1, BIAS_OR=-0.5, BIAS_AND=-1.5, W3=1, W4=-1, BIAS_OUTPUT=-0.5</strong>)
                    with a step activation, achieving <strong>0 loss</strong> and <strong>100% accuracy (4/4)</strong> directly in a single forward pass.
                  </p>
                </ChartCard>

                <ChartCard
                  title="Actual Python Implementation & Output (MLP_XOR.py)"
                  subtitle={MLP_XOR_DATA.filePath}
                >
                  <pre className="code-block" style={{ marginBlockEnd: '0.85rem' }}>
                    {MLP_XOR_DATA.code}
                  </pre>
                  <pre className="terminal-block">{MLP_XOR_DATA.terminalOutput}</pre>
                </ChartCard>
              </section>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
