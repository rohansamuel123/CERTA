import { useEffect, useRef, type ReactNode } from 'react'
import { Activity, ArrowRight, CircleDot, Workflow } from 'lucide-react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { GraphEvent, Metric, Problem } from './types'

export const running = (status?: string) => status === 'QUEUED' || status === 'RUNNING'
export const verified = (status?: string) => !!status && [
  'NUMERICALLY_VERIFIED_WITHIN_TOLERANCE', 'OPTIMAL_CERTIFIED', 'INFEASIBLE_CERTIFIED', 'UNBOUNDED_CERTIFIED',
].includes(status)
export const statusText = (text?: string) => text === 'NUMERICALLY_VERIFIED_WITHIN_TOLERANCE'
  ? 'Verified within tolerance' : (text || 'No active run').toLowerCase().replaceAll('_', ' ').replace(/^./, s => s.toUpperCase())
export const fmt = (value?: number | null, digits = 3) => value == null || !Number.isFinite(value) ? '—'
  : value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 1e5) ? value.toExponential(2)
  : value.toLocaleString(undefined, {maximumFractionDigits: digits})
export const seconds = (value?: number | null) => value == null ? '—' : fmt(value) + ' s'
export const percent = (value?: number | null) => value == null ? '—' : fmt(value * 100, 1) + '%'

export function Badge({status}: {status?: string}) {
  return <span className={'status ' + (verified(status) || status === 'COMPLETED' ? 'good' : running(status) ? 'active'
    : status && /FAILED|FAILURE|LIMIT|UNVERIFIED/.test(status) ? 'warn' : 'neutral')}>
    <CircleDot size={12}/>{statusText(status)}
  </span>
}

export function Panel({title, action, children, className = ''}: {
  title: string; action?: ReactNode; children: ReactNode; className?: string
}) {
  return <section className={'panel ' + className}><div className="panel-head"><h2>{title}</h2>{action}</div>{children}</section>
}

export function Empty({title, detail, action}: {title: string; detail: string; action?: ReactNode}) {
  return <div className="empty"><div className="empty-icon"><Activity size={20}/></div>
    <strong>{title}</strong><p>{detail}</p>{action}</div>
}

export function PageHead({title, detail, actions}: {title: string; detail: string; actions?: ReactNode}) {
  return <div className="page-head"><div><h1>{title}</h1><p>{detail}</p></div>{actions && <div className="actions">{actions}</div>}</div>
}

export function Architecture() {
  const steps = [
    ['LP input', 'MPS · JSON'], ['Sparse preprocessing', 'Presolve · scaling'], ['CPU / GPU PDHG', 'Primal-dual iterates'],
    ['Quality monitor', 'Residuals · gap'], ['CPAR controller', 'Predict · select'],
    ['Adaptive actions', 'Refine · escalate · restart'], ['Independent verifier', 'Original LP checks'], ['Final result', 'Status · certificate'],
  ]
  return <Panel title="Solver architecture" action={<Workflow size={18} className="muted"/>}>
    <div className="architecture">{steps.map(([name, detail], i) => <div className={'stage stage-' + (i + 1)} key={name}>
      <div className="stage-node"><span className="stage-dot"/><div><strong>{name}</strong><small>{detail}</small></div></div>
      {i < steps.length - 1 && <ArrowRight className="stage-arrow" size={14}/>}
    </div>)}</div>
  </Panel>
}

type Series = {key: keyof Metric; label: string; color: string}
export function MonitorChart({items, series, log = false, time = false}: {
  items: Metric[]; series: Series[]; log?: boolean; time?: boolean
}) {
  if (!items.length) return <div className="chart-empty"><Empty title="Waiting for solver data"
    detail="Run an optimization to see measured convergence."/></div>
  const stride = Math.max(1, Math.ceil(items.length / 1000))
  const data = items.filter((_, i) => i % stride === 0 || i === items.length - 1).map(item => {
    const values: Record<string, number | null> = {axis: time ? item.elapsed : item.iteration}
    for (const s of series) {
      const value = item[s.key]
      values[s.key] = typeof value === 'number' && Number.isFinite(value) ?
        (log ? Math.log10(Math.max(Math.abs(value), 1e-16)) : value) : null
    }
    return values
  })
  return <><div className="legend">{series.map(s => <span key={s.key}><i style={{background:s.color}}/>{s.label}</span>)}</div>
    <div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{top: 12, right: 20, bottom: 0, left: 4}}>
      <CartesianGrid stroke="var(--line)" strokeDasharray="3 5" vertical={false}/>
      <XAxis type="number" dataKey="axis" domain={['dataMin','dataMax']} stroke="var(--muted)" tickLine={false}
        axisLine={false} minTickGap={45} tickFormatter={v => time ? seconds(v) : fmt(v)}/>
      <YAxis width={63} stroke="var(--muted)" tickLine={false} axisLine={false}
        tickFormatter={v => log ? fmt(10 ** v, 1) : fmt(v, 1)}/>
      <Tooltip formatter={(value: number, name: string) => [fmt(log ? 10 ** value : value, 6), name]}
        labelFormatter={v => time ? seconds(v) : 'Iteration ' + fmt(v)}
        contentStyle={{background:'var(--panel)', border:'1px solid var(--line)', borderRadius:8}}/>
      {series.map(s => <Line key={s.key} dataKey={s.key} name={s.label} type="linear" stroke={s.color}
        strokeWidth={2} dot={data.length < 2} isAnimationActive={false} connectNulls={false}/>)}
    </LineChart></ResponsiveContainer></div></>
}

export function Sparsity({problem}: {problem: Problem}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current, context = canvas?.getContext('2d')
    if (!canvas || !context) return
    context.clearRect(0, 0, canvas.width, canvas.height)
    context.fillStyle = '#9582ff'
    for (const [row, col] of problem.sparsity_sample) {
      const x = col * (canvas.width - 6) / Math.max(problem.variables - 1, 1)
      const y = row * (canvas.height - 6) / Math.max(problem.rows - 1, 1)
      context.fillRect(x + 1, y + 1, 4, 4)
    }
  }, [problem])
  return <canvas className="sparsity" ref={ref} width={600} height={180}
    aria-label={`Sampled sparsity plot for a ${problem.rows} by ${problem.variables} matrix`}/>
}

export function GraphCanvas({event}: {event: GraphEvent}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current, ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    const rows = event.rows.slice(0, 18), variables = event.variables.slice(0, 18)
    const positions = (values: number[]) => new Map(values.map((id, i) => [id, 30 + i * (canvas.height - 60) / Math.max(values.length - 1, 1)]))
    const source = positions(rows), target = positions(variables)
    ctx.strokeStyle = '#6356a2'
    ctx.globalAlpha = 0.55
    for (const [row, col] of event.edges) {
      const y1 = source.get(row), y2 = target.get(col)
      if (y1 == null || y2 == null) continue
      ctx.beginPath(); ctx.moveTo(145, y1); ctx.bezierCurveTo(260,y1,340,y2,455,y2); ctx.stroke()
    }
    ctx.globalAlpha = 1
    ctx.font = '11px monospace'
    for (const [map, x, prefix, color] of [[source,145,'C','#67a3ff'],[target,455,'X','#ffab74']] as const) {
      for (const [id,y] of map) {
        ctx.fillStyle = prefix === 'C' && event.seeds.includes(id) ? '#f58291' : color
        ctx.beginPath(); ctx.arc(x,y,4,0,Math.PI*2); ctx.fill()
        ctx.textAlign = prefix === 'C' ? 'right' : 'left'
        ctx.fillText(prefix + id, x + (prefix === 'C' ? -12 : 12), y + 4)
      }
    }
  }, [event])
  return <canvas className="graph" ref={ref} width={600} height={425}
    aria-label="Sampled constraint-variable refinement graph"/>
}

