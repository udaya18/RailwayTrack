export default function ChartCard({ title, subtitle, action, fullWidth = false, children }) {
  return (
    <section className={`chart-card ${fullWidth ? 'chart-card-full' : ''}`}>
      <div className="chart-card-header">
        <div>
          <h2 className="chart-card-title">{title}</h2>
          {subtitle && <p className="chart-card-subtitle">{subtitle}</p>}
        </div>
        {action && <div className="chart-card-action">{action}</div>}
      </div>
      <div className="chart-card-body">{children}</div>
    </section>
  );
}
