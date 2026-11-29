export function PerceptronDiagram({ title = 'Single-Layer Perceptron', w1 = 1, w2 = 1, bias = -1.5, outputLabel = 'y = step(z)' }) {
  return (
    <div className="diagram-wrap" role="img" aria-label={`${title} neural network diagram`}>
      <svg viewBox="0 0 640 240" className="nn-svg">
        <defs>
          <marker id="arrowBlue" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
            <path d="M0,0 L8,4 L0,8 Z" fill="#2563eb" />
          </marker>
        </defs>

        {/* Connections */}
        <line x1="120" y1="70" x2="292" y2="120" stroke="#2563eb" strokeWidth="2.5" markerEnd="url(#arrowBlue)" />
        <line x1="120" y1="170" x2="292" y2="120" stroke="#2563eb" strokeWidth="2.5" markerEnd="url(#arrowBlue)" />
        <line x1="340" y1="38" x2="340" y2="76" stroke="#0284c7" strokeWidth="2.2" strokeDasharray="4 3" markerEnd="url(#arrowBlue)" />
        <line x1="388" y1="120" x2="500" y2="120" stroke="#2563eb" strokeWidth="2.5" markerEnd="url(#arrowBlue)" />

        {/* Weight labels */}
        <rect x="176" y="64" width="62" height="24" rx="6" fill="#eff6ff" stroke="#bfdbfe" />
        <text x="207" y="80" textAnchor="middle" fontSize="12" fontWeight="700" fill="#1e3a8a">W1 = {w1}</text>

        <rect x="176" y="150" width="62" height="24" rx="6" fill="#eff6ff" stroke="#bfdbfe" />
        <text x="207" y="166" textAnchor="middle" fontSize="12" fontWeight="700" fill="#1e3a8a">W2 = {w2}</text>

        {/* Bias node */}
        <rect x="284" y="12" width="112" height="26" rx="13" fill="#e0f2fe" stroke="#7dd3fc" />
        <text x="340" y="29" textAnchor="middle" fontSize="12" fontWeight="700" fill="#0369a1">Bias = {bias}</text>

        {/* Input nodes */}
        <circle cx="90" cy="70" r="28" fill="#0f172a" stroke="#3b82f6" strokeWidth="2.5" />
        <text x="90" y="75" textAnchor="middle" fontSize="14" fontWeight="700" fill="#ffffff">x1</text>

        <circle cx="90" cy="170" r="28" fill="#0f172a" stroke="#3b82f6" strokeWidth="2.5" />
        <text x="90" y="175" textAnchor="middle" fontSize="14" fontWeight="700" fill="#ffffff">x2</text>

        {/* Neuron body */}
        <rect x="296" y="80" width="90" height="80" rx="16" fill="#1e3a8a" stroke="#60a5fa" strokeWidth="2.5" />
        <text x="341" y="114" textAnchor="middle" fontSize="13" fontWeight="700" fill="#ffffff">Σ + b</text>
        <text x="341" y="135" textAnchor="middle" fontSize="11" fill="#bfdbfe">step(z)</text>

        {/* Output node */}
        <circle cx="536" cy="120" r="30" fill="#059669" stroke="#34d399" strokeWidth="2.5" />
        <text x="536" y="124" textAnchor="middle" fontSize="12" fontWeight="700" fill="#ffffff">{outputLabel}</text>
      </svg>
    </div>
  );
}

export function MlpXorDiagram() {
  return (
    <div className="diagram-wrap" role="img" aria-label="Multi-Layer Perceptron XOR architecture diagram">
      <svg viewBox="0 0 700 260" className="nn-svg">
        <defs>
          <marker id="arrowMlp" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
            <path d="M0,0 L8,4 L0,8 Z" fill="#2563eb" />
          </marker>
        </defs>

        {/* Layer labels */}
        <text x="90" y="24" textAnchor="middle" fontSize="12" fontWeight="700" fill="#475569">INPUT LAYER</text>
        <text x="340" y="24" textAnchor="middle" fontSize="12" fontWeight="700" fill="#475569">HIDDEN LAYER</text>
        <text x="595" y="24" textAnchor="middle" fontSize="12" fontWeight="700" fill="#475569">OUTPUT LAYER</text>

        {/* Input -> Hidden edges */}
        <line x1="118" y1="88" x2="292" y2="88" stroke="#2563eb" strokeWidth="2.2" markerEnd="url(#arrowMlp)" />
        <line x1="118" y1="88" x2="292" y2="188" stroke="#2563eb" strokeWidth="2.2" markerEnd="url(#arrowMlp)" />
        <line x1="118" y1="188" x2="292" y2="88" stroke="#2563eb" strokeWidth="2.2" markerEnd="url(#arrowMlp)" />
        <line x1="118" y1="188" x2="292" y2="188" stroke="#2563eb" strokeWidth="2.2" markerEnd="url(#arrowMlp)" />

        {/* Hidden -> Output edges */}
        <line x1="388" y1="88" x2="560" y2="138" stroke="#2563eb" strokeWidth="2.5" markerEnd="url(#arrowMlp)" />
        <line x1="388" y1="188" x2="560" y2="138" stroke="#dc2626" strokeWidth="2.5" markerEnd="url(#arrowMlp)" />

        {/* Edge weights */}
        <text x="200" y="78" textAnchor="middle" fontSize="11" fontWeight="700" fill="#1e3a8a">W1=1</text>
        <text x="200" y="206" textAnchor="middle" fontSize="11" fontWeight="700" fill="#1e3a8a">W2=1</text>
        <text x="476" y="102" textAnchor="middle" fontSize="11" fontWeight="700" fill="#1e3a8a">W3 = +1</text>
        <text x="476" y="182" textAnchor="middle" fontSize="11" fontWeight="700" fill="#dc2626">W4 = -1</text>

        {/* Input nodes */}
        <circle cx="90" cy="88" r="28" fill="#0f172a" stroke="#3b82f6" strokeWidth="2.5" />
        <text x="90" y="93" textAnchor="middle" fontSize="14" fontWeight="700" fill="#ffffff">x1</text>

        <circle cx="90" cy="188" r="28" fill="#0f172a" stroke="#3b82f6" strokeWidth="2.5" />
        <text x="90" y="193" textAnchor="middle" fontSize="14" fontWeight="700" fill="#ffffff">x2</text>

        {/* Hidden nodes */}
        <rect x="296" y="56" width="90" height="64" rx="14" fill="#1e3a8a" stroke="#60a5fa" strokeWidth="2.5" />
        <text x="341" y="83" textAnchor="middle" fontSize="13" fontWeight="700" fill="#ffffff">A (OR)</text>
        <text x="341" y="103" textAnchor="middle" fontSize="11" fill="#bfdbfe">b = -0.5</text>

        <rect x="296" y="156" width="90" height="64" rx="14" fill="#1e3a8a" stroke="#60a5fa" strokeWidth="2.5" />
        <text x="341" y="183" textAnchor="middle" fontSize="13" fontWeight="700" fill="#ffffff">B (AND)</text>
        <text x="341" y="203" textAnchor="middle" fontSize="11" fill="#bfdbfe">b = -1.5</text>

        {/* Output node */}
        <rect x="564" y="104" width="96" height="68" rx="16" fill="#059669" stroke="#34d399" strokeWidth="2.5" />
        <text x="612" y="133" textAnchor="middle" fontSize="13" fontWeight="700" fill="#ffffff">Y (XOR)</text>
        <text x="612" y="153" textAnchor="middle" fontSize="11" fill="#d1fae5">b = -0.5</text>
      </svg>
    </div>
  );
}
