import { useState } from 'react'
import { api, usePoll, inr, pct, ago } from '../api'
import { Err, useToast } from '../ui'

export default function Governance() {
  const pending = usePoll('/approvals?status=pending', 3000)
  const decided = usePoll('/approvals?status=decided&limit=15', 8000)
  const rules = usePoll('/pricing-rules', 8000)
  const prods = usePoll('/products', 30000)
  const priv = usePoll('/privacy/report', 20000)
  const [sku, setSku] = useState('')
  const [form, setForm] = useState({ floor: '', ceiling: '', max_step: '', note: '' })
  const [toast, say] = useToast()

  const fill = (s) => {
    setSku(s)
    const r = (rules.data?.rules || []).find((x) => x.sku === s)
    setForm({
      floor: r?.floor != null ? String(r.floor) : '',
      ceiling: r?.ceiling != null ? String(r.ceiling) : '',
      max_step: r?.max_step != null ? String(Math.round(r.max_step * 100)) : '',
      note: r?.note || '',
    })
  }
  const ruleBody = () => ({
    floor: form.floor === '' ? null : Number(form.floor),
    ceiling: form.ceiling === '' ? null : Number(form.ceiling),
    max_step: form.max_step === '' ? null : Number(form.max_step) / 100,
    note: form.note || null,
  })
  const save = async () => {
    if (!sku) return
    try {
      await api.put(`/pricing-rules/${sku}`, ruleBody())
      say('Rule saved — recommendations use it immediately'); rules.reload()
    } catch (e) { say('Could not save: ' + e.message) }
  }
  const clear = async () => {
    if (!sku) return
    try {
      await api.put(`/pricing-rules/${sku}`, { floor: null, ceiling: null, max_step: null, note: null })
      setForm({ floor: '', ceiling: '', max_step: '', note: '' })
      say('Rule cleared — global guardrails apply'); rules.reload()
    } catch (e) { say('Could not clear: ' + e.message) }
  }
  const decide = async (id, ok) => {
    try {
      await api.post(`/approvals/${id}/${ok ? 'approve' : 'reject'}`)
      say(ok ? 'Approved and applied' : 'Change rejected')
      pending.reload(); decided.reload()
    } catch (e) { say(e.message) }
  }

  const pend = pending.data || []
  const inForce = rules.data?.rules || []
  const d = rules.data?.defaults
  const product = (prods.data?.products || []).find((p) => p.sku === sku)

  return (
    <>
      <div className="top">
        <div>
          <h1>Pricing governance</h1>
          <div className="sub">Per-SKU pricing conditions plus a review step for large automated price changes.</div>
        </div>
      </div>
      <Err e={pending.error || rules.error} />

      <div className="grid g2" style={{ marginBottom: 14 }}>
        <div className="card">
          <h2>Awaiting approval {pend.length > 0 && <span className="pill warn">{pend.length}</span>}</h2>
          {pend.length === 0 ? (
            <div className="muted">Nothing waiting. When approval is on, automated changes above the threshold land here instead of being applied.</div>
          ) : (
            <div className="scroll" style={{ maxHeight: 'none' }}>
              <table>
                <thead><tr><th>Product</th><th className="r">From</th><th className="r">To</th><th className="r">Change</th><th>Why</th><th>When</th><th></th></tr></thead>
                <tbody>
                  {pend.map((a) => (
                    <tr key={a.id}>
                      <td><b>{a.name}</b> <span className="muted">{a.sku}</span></td>
                      <td className="r">{inr(a.old_price)}</td>
                      <td className="r"><b>{inr(a.new_price)}</b></td>
                      <td className="r"><span className={a.change_pct > 0 ? 'up' : 'down'}>{pct(a.change_pct)}</span></td>
                      <td><span className="pill">{a.source}</span></td>
                      <td className="muted">{ago(a.ts)}</td>
                      <td>
                        <div className="row" style={{ gap: 6 }}>
                          <button className="btn sm primary" onClick={() => decide(a.id, true)}>Approve</button>
                          <button className="btn sm" onClick={() => decide(a.id, false)}>Reject</button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <h2>Set a pricing condition</h2>
          <label className="f" style={{ marginBottom: 10 }}>
            Product
            <select value={sku} onChange={(e) => fill(e.target.value)}>
              <option value="">Choose a product…</option>
              {(prods.data?.products || []).map((p) => (
                <option key={p.sku} value={p.sku}>{p.name} · {p.sku}</option>
              ))}
            </select>
          </label>
          {product && (
            <div className="sub" style={{ marginBottom: 10 }}>
              Current price {inr(product.current_price)} · unit cost {inr(product.cost)} · reference {inr(product.ref_price)}
            </div>
          )}
          <div className="grid g4" style={{ marginBottom: 10 }}>
            <label className="f">Floor ₹<input type="number" placeholder="cost-based" value={form.floor} onChange={(e) => setForm({ ...form, floor: e.target.value })} /></label>
            <label className="f">Ceiling ₹<input type="number" placeholder="x1.35 ref" value={form.ceiling} onChange={(e) => setForm({ ...form, ceiling: e.target.value })} /></label>
            <label className="f">Max step %<input type="number" placeholder={d ? Math.round(d.max_step * 100) : ''} value={form.max_step} onChange={(e) => setForm({ ...form, max_step: e.target.value })} /></label>
            <label className="f">Note<input type="text" placeholder="e.g. premium SKU" value={form.note} onChange={(e) => setForm({ ...form, note: e.target.value })} /></label>
          </div>
          <div className="row">
            <button className="btn primary" disabled={!sku} onClick={save}>Save rule</button>
            <button className="btn" disabled={!sku} onClick={clear}>Clear rule</button>
          </div>
          <div className="sub" style={{ marginTop: 8 }}>
            Leave a field empty to fall back to the global guardrail
            {d && <> (floor from min margin {Math.round(d.min_margin * 100)}%, ceiling x{d.max_price_ratio.toFixed(2)} reference, max step ±{Math.round(d.max_step * 100)}%)</>}.
          </div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 14 }}>
        <h2>Conditions in force</h2>
        {inForce.length === 0 ? (
          <div className="muted">No per-SKU rules yet. Global guardrails apply to every product.</div>
        ) : (
          <div className="scroll" style={{ maxHeight: 'none' }}>
            <table>
              <thead><tr><th>Product</th><th className="r">Floor</th><th className="r">Ceiling</th><th className="r">Max step</th><th>Note</th><th></th></tr></thead>
              <tbody>
                {inForce.map((r) => (
                  <tr key={r.sku} className="click" onClick={() => fill(r.sku)}>
                    <td><b>{r.name}</b> <span className="muted">{r.sku}</span></td>
                    <td className="r">{r.floor != null ? inr(r.floor) : <span className="muted">default</span>}</td>
                    <td className="r">{r.ceiling != null ? inr(r.ceiling) : <span className="muted">default</span>}</td>
                    <td className="r">{r.max_step != null ? '±' + Math.round(r.max_step * 100) + '%' : <span className="muted">default</span>}</td>
                    <td className="muted">{r.note || '—'}</td>
                    <td><button className="btn sm" onClick={(e) => { e.stopPropagation(); fill(r.sku) }}>Edit</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card">
        <h2>Recent decisions</h2>
        {(decided.data || []).length === 0 ? (
          <div className="muted">No decisions yet.</div>
        ) : (
          <div className="scroll" style={{ maxHeight: 'none' }}>
            <table>
              <thead><tr><th>Product</th><th className="r">From</th><th className="r">To</th><th className="r">Change</th><th>Status</th><th>By</th><th>When</th></tr></thead>
              <tbody>
                {(decided.data || []).map((a) => (
                  <tr key={a.id}>
                    <td>{a.name} <span className="muted">{a.sku}</span></td>
                    <td className="r">{inr(a.old_price)}</td>
                    <td className="r">{inr(a.new_price)}</td>
                    <td className="r">{pct(a.change_pct)}</td>
                    <td><span className={'pill ' + (a.status === 'approved' ? 'ok' : 'flash')}>{a.status}</span></td>
                    <td className="muted">{a.decided_by || '—'}</td>
                    <td className="muted">{a.decided_ts ? ago(a.decided_ts) : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      <div className="card" style={{ marginTop: 14 }}>
        <h2>Privacy boundary</h2>
        {!priv.data ? <div className="muted">Loading privacy report…</div> : (
          <>
            <div className="row" style={{ marginBottom: 10 }}>
              <span className="pill ok">k-anonymity ≥ {priv.data.policy.k_min} orders</span>
              <span className="pill">Laplace · ε = {priv.data.policy.epsilon}</span>
              <span className="pill">{priv.data.sku_segment_pairs.suppressed} of {priv.data.sku_segment_pairs.total} SKU/segment pairs below k</span>
            </div>
            <div className="scroll" style={{ maxHeight: 'none' }}>
              <table>
                <thead><tr><th>Segment</th><th className="r">Orders behind the price</th><th className="r">Published multiplier</th><th>Status</th></tr></thead>
                <tbody>
                  {priv.data.segments.map((s) => (
                    <tr key={s.segment}>
                      <td>{s.segment}</td>
                      <td className="r">{s.n_orders.toLocaleString('en-IN')}</td>
                      <td className="r">x{s.multiplier.toFixed(3)}</td>
                      <td>{s.suppressed
                        ? <span className="pill warn">suppressed (below k)</span>
                        : <span className="pill ok">published with noise</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="sub" style={{ marginTop: 8 }}>
              Never used by the engine or sent to the LLM: {priv.data.policy.never_used.join(', ')}.
            </div>
          </>
        )}
      </div>
      {toast && <div className="toast">{toast}</div>}
    </>
  )
}
