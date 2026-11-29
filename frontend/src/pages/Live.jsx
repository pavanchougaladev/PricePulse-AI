import { useState } from 'react'
import { api, usePoll, ago } from '../api'
import { Err, Feed, Kpi, useToast } from '../ui'

export default function Live({ open }) {
  const s = usePoll('/stream/status', 3000)
  const alerts = usePoll('/alerts?limit=20', 3000)
  const mt = usePoll('/market/trends', 15000)
  const [sku, setSku] = useState('')
  const [toast, setToast] = useToast(2500)
  const rows = s.data?.rows || []
  const model = mt.data?.model || {}
  const adapt = mt.data?.adaptation || {}
  const signed = (v, digits = 1) => v == null ? '–' : (v > 0 ? '+' : '') + Number(v).toFixed(digits) + '%'
  const trigger = async () => {
    const target = sku || rows[rows.length - 1]?.sku
    if (!target) return
    try {
      await api.post('/stream/flash', { sku: target, orders: 45 })
      setToast('Flash sale simulated: 45 orders in the last 90 seconds')
      s.reload(); alerts.reload()
    } catch (e) {
      setToast('Could not simulate a flash sale: ' + e.message)
    }
  }
  return (
    <>
      <div className="top">
        <div><h1>Live market</h1><div className="sub">Orders are counted in 5-minute windows that slide every minute. A product is flagged when its window holds at least {s.data?.min_orders ?? 10} orders and runs {s.data?.trigger_ratio ?? 3}x above its last-hour baseline.</div></div>
      </div>
      <Err e={s.error} />
      <div className="grid g4" style={{ marginBottom: 14 }}>
        <Kpi label="Flash sales active" value={s.data?.active ?? '…'} />
        <Kpi label="Products tracked" value={rows.length} />
        <div className="card" style={{ gridColumn: 'span 2' }}>
          <div className="l muted">Simulate a demand spike</div>
          <div className="row" style={{ marginTop: 6 }}>
            <select value={sku} onChange={(e) => setSku(e.target.value)} aria-label="Product">
              <option value="">Pick a product…</option>
              {[...rows].sort((a, b) => a.name.localeCompare(b.name)).map((r) => <option key={r.sku} value={r.sku}>{r.name} ({r.sku})</option>)}
            </select>
            <button className="btn danger" disabled={!sku} onClick={trigger}>Trigger flash sale</button>
          </div>
        </div>
      </div>
      <div className="card" style={{ marginBottom: 14 }}>
        <h2>Market intelligence <span className="sub" style={{ fontWeight: 400 }}>· {model.algorithm || 'supervised demand forecast'}, re-scored every {adapt.rescore_seconds ?? 10}s</span></h2>
        <div className="sub" style={{ marginBottom: 8 }}>
          Holdout R² <b>{model.r2 ?? '…'}</b> · MAE <b>{model.mae ?? '…'}</b> vs naïve <b>{model.baseline_mae ?? '…'}</b>
          {' '}(skill <b>{model.skill == null ? '…' : (model.skill * 100).toFixed(1) + '%'}</b>) · directional hit-rate
          <b> {model.directional_accuracy == null ? '…' : (model.directional_accuracy * 100).toFixed(0) + '%'}</b>
          {model.drivers?.length ? <> · top drivers: {model.drivers.slice(0, 3).map((d) => d.feature).join(', ')}</> : null}
          {adapt.updated_at ? <> · updated {adapt.updated_at.slice(11)}</> : null}
        </div>
        <div className="scroll" style={{ maxHeight: 'none' }}>
          <table>
            <thead><tr><th>Category</th><th className="r">Supervised forecast</th><th className="r">Week momentum</th><th className="r">Live velocity</th><th className="r">Blended signal</th><th className="r">Price tilt</th><th>Direction</th></tr></thead>
            <tbody>
              {(mt.data?.trends || []).map((t) => (
                <tr key={t.category}>
                  <td>{t.category}</td>
                  <td className="r">{signed(t.model_change_pct)}</td>
                  <td className="r">{signed(t.history_momentum_pct)}</td>
                  <td className="r">{signed(t.live_velocity_pct)}</td>
                  <td className="r"><b>{signed(t.momentum_pct)}</b></td>
                  <td className="r"><b>x{t.multiplier.toFixed(3)}</b></td>
                  <td><span className={'pill' + (t.direction === 'up' ? ' warn' : t.direction === 'down' ? ' ok' : '')}>{t.direction}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="sub" style={{ marginTop: 6 }}>
          The supervised model forecasts next-7-day category demand from demand momentum, own/competitor price moves and the festival calendar;
          it is blended with live order velocity ({Math.round((1 - (adapt.live_weight ?? 0.3)) * 100)}% model / {Math.round((adapt.live_weight ?? 0.3) * 100)}% live). {adapt.skus_up ?? 0} SKUs tilted up and {adapt.skus_down ?? 0} down,
          capped at ±{adapt.max_tilt_pct ?? 5}% ({adapt.max_abs_tilt_pct ?? 0}% max). The engine applies the tilt as its own pricing step; refit every {Math.round((adapt.refit_seconds ?? 300) / 60)} min.
        </div>
      </div>
      <div className="grid g21">
        <div className="card" style={{ padding: 0 }}>
          <div className="scroll" style={{ maxHeight: '65vh' }}>
            <table>
              <thead><tr><th>Product</th><th>Category</th><th className="r">Orders (5 min)</th><th className="r">Baseline</th><th className="r">Spike</th><th className="r">Price boost</th><th>Status</th></tr></thead>
              <tbody>
                {rows.slice(0, 40).map((r) => (
                  <tr key={r.sku} className="click" onClick={() => open(r.sku)}>
                    <td><b>{r.name}</b></td><td>{r.category}</td><td className="r">{r.window_orders}</td><td className="r">{r.baseline}</td>
                    <td className="r">x{r.ratio}</td><td className="r">{r.flash ? 'x' + r.multiplier : '–'}</td>
                    <td>{r.flash ? <span className="pill flash">flash sale</span> : <span className="pill ok">normal</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="card"><h2>Alerts</h2>{alerts.data && <Feed items={alerts.data} ts={ago} />}</div>
      </div>
      {toast && <div className="toast">{toast}</div>}
    </>
  )
}
