import { useMemo, useState } from 'react'
import { ArrowDownToLine, CircleStop, FileCheck2, GitBranch, Play, ShieldCheck } from 'lucide-react'
import { Badge, Empty, fmt, GraphCanvas, MonitorChart, PageHead, Panel, percent, running, seconds, statusText, verified } from './components'
import { post } from './workspace'
import type { Decision, GraphEvent, Job, Metric, Problem, Report, Result } from './types'

const colors = {purple:'#a38bfa', blue:'#619ffc', green:'#55dcb4', orange:'#ffaf77'}

export function Live({job, trace, result, onCancel}: {job?: Job; trace: Metric[]; result?: Result; onCancel: () => void}) {
  const latest = trace.at(-1) ?? job?.latest
  const tiles = [
    ['Iterations',fmt(result?.iterations ?? latest?.iteration)], ['Elapsed time',seconds(result?.runtime ?? latest?.elapsed)],
    ['Compute backend',result?.backend ?? latest?.backend ?? '—'], ['Precision',(result?.precision ?? latest?.precision ?? '—').toUpperCase()],
    ['Primal objective',fmt(latest?.primal_objective)], ['Dual objective',fmt(latest?.dual_objective)],
    ['Relative gap',fmt(latest?.relative_gap)], ['Numerical merit',fmt(latest?.merit)],
  ]
  return <><PageHead title="Live solver monitor" detail="Inspect measured convergence and solver state."
    actions={<><Badge status={job?.status}/>{running(job?.status) && <button className="button" onClick={onCancel}><CircleStop size={16}/>Cancel run</button>}</>}/>
    <div className="metric-grid">{tiles.map(([label,value])=><div className="metric-card" key={label}>
      <span>{label}</span><strong>{value}</strong></div>)}</div>
    {(latest || result?.detail || result?.fallback) && <div className="inline-info">
      {latest && <>Action <strong>{latest.action}</strong> · Verification <strong>{statusText(result?.verification?.status ?? latest.verification_status)}</strong></>}
      {result?.detail && <p>{result.detail}</p>}{result?.fallback && <p>Backend fallback · {result.fallback}</p>}
    </div>}
    <div className="columns"><Panel title="Feasibility residuals"><MonitorChart items={trace} log series={[
      {key:'primal_residual',label:'Primal residual',color:colors.purple},{key:'dual_residual',label:'Dual residual',color:colors.blue}
    ]}/></Panel><Panel title="Relative gap and numerical merit"><MonitorChart items={trace} log time series={[
      {key:'relative_gap',label:'Absolute relative gap',color:colors.green},{key:'merit',label:'Numerical merit',color:colors.orange}
    ]}/></Panel><Panel title="Objective convergence"><MonitorChart items={trace} series={[
      {key:'primal_objective',label:'Primal objective',color:colors.blue},{key:'dual_objective',label:'Dual objective',color:colors.green}
    ]}/></Panel><Panel title="Iteration batch duration"><MonitorChart items={trace}
      series={[{key:'batch_seconds',label:'Batch duration (s)',color:colors.purple}]}/></Panel></div>
    <Panel title="Execution timeline"><Timeline trace={trace}/></Panel>
  </>
}

function Timeline({trace}: {trace: Metric[]}) {
  const phases = trace.filter((point,i)=> i === 0 || point.action !== trace[i-1].action
    || point.backend !== trace[i-1].backend || point.precision !== trace[i-1].precision).slice(-50)
  return phases.length ? <div className="timeline">{phases.map(phase=><div key={phase.iteration}>
    <i className={phase.backend === 'cuda' ? 'gpu' : ''}/><span className="mono">{fmt(phase.iteration)}</span>
    <strong>{statusText(phase.action)}</strong><small>{phase.backend} · {phase.precision.toUpperCase()}</small>
  </div>)}</div> : <Empty title="No execution phases" detail="Backend, precision, and action changes appear during runs."/>
}

export function Decisions({items}: {items: Decision[]}) {
  const [selected,setSelected] = useState<number>()
  const notable = useMemo(()=>items.filter(item=>item.action !== 'continue'),[items])
  const [all,setAll] = useState(false)
  const display = all ? items : notable.length ? notable : items
  const item = display.find(value=>value.iteration===selected) ?? display.at(-1)
  return <><PageHead title="Adaptive decision explorer" detail="Review CPAR’s measured costs, convergence estimates, and action selection."/>
    <div className="columns explorer"><Panel title="Decision history" action={<label className="toggle"><input type="checkbox" checked={all}
      onChange={e=>{setAll(e.target.checked); setSelected(undefined)}}/> Include continue</label>}>
      {display.length ? <div className="list scroll">{display.slice(-100).reverse().map(d=><button key={d.iteration + d.action}
        className={item === d ? 'selected' : ''} onClick={()=>setSelected(d.iteration)}>
        <GitBranch size={16}/><strong>{statusText(d.action)}</strong><small>Iteration {fmt(d.iteration)}</small></button>)}</div>
        : <Empty title="No adaptive decisions" detail="Run the adaptive strategy to populate the decision history."/>}
    </Panel><Panel title="Action analysis">
      {item ? <div className="panel-body"><div className="detail-banner"><strong>{statusText(item.action)}</strong><p>{item.reason}</p></div>
        <dl className="grid-facts"><div><dt>Confidence</dt><dd>{percent(item.confidence)}</dd></div>
          <div><dt>Convergence rate</dt><dd>{fmt(item.convergence_rate)}</dd></div>
          <div><dt>Observed cost</dt><dd>{seconds(item.observed_seconds)}</dd></div>
          <div><dt>Merit change</dt><dd>{fmt(item.improvement)}</dd></div>
          <div><dt>Precision at decision</dt><dd>{item.precision?.toUpperCase() ?? '—'}</dd></div>
          <div><dt>Elapsed</dt><dd>{seconds(item.elapsed)}</dd></div></dl>
        {item.estimates && <div className="table-wrap"><table><thead><tr><th>Action</th><th>Estimated time</th><th>Risk score</th><th>Decision rule</th></tr></thead>
          <tbody>{Object.entries(item.estimates).map(([name,data])=><tr key={name} className={name === item.action ? 'chosen' : ''}>
            <td>{statusText(name)}</td><td>{seconds(data.seconds)}</td><td>{fmt(data.score)}</td><td>{data.reason}</td></tr>)}</tbody></table></div>}
      </div> : <Empty title="No decision selected" detail="Select a decision to inspect its prediction and alternatives."/>}
    </Panel></div>
  </>
}

export function GraphExplorer({items}: {items: GraphEvent[]}) {
  const [selected,setSelected] = useState<number>()
  const event = items.find(value=>value.iteration===selected) ?? items.at(-1)
  return <><PageHead title="Graph refinement explorer" detail="Inspect the constraint-variable neighborhoods selected by GSCR."/>
    <div className="columns explorer"><Panel title="Refinement events">
      {items.length ? <div className="list">{items.map(g=><button key={g.iteration} className={event===g ? 'selected':''}
        onClick={()=>setSelected(g.iteration)}><GitBranch size={16}/><strong>{g.accepted?'Accepted':'Rolled back'}</strong>
        <small>Iteration {g.iteration}</small></button>)}</div> :
        <Empty title="No graph refinement events" detail="Events appear when CPAR selects localized refinement."/>}
    </Panel><Panel title="Constraint-variable neighborhood">
      {event ? <div className="panel-body"><div className="legend">
        <span><i style={{background:colors.blue}}/>Affected constraints</span><span><i style={{background:'#f58291'}}/>Residual seeds</span>
        <span><i style={{background:colors.orange}}/>Selected variables</span></div>
        <GraphCanvas event={event}/><dl className="grid-facts"><div><dt>Affected rows</dt><dd>{event.rows.length}</dd></div>
          <div><dt>Variables</dt><dd>{event.variables.length}</dd></div><div><dt>Variable reduction</dt><dd>{percent(event.reduction)}</dd></div>
          <div><dt>Merit before</dt><dd>{fmt(event.merit_before)}</dd></div><div><dt>Merit after</dt><dd>{fmt(event.merit_after)}</dd></div>
          <div><dt>Selection time</dt><dd>{seconds(event.selection_seconds)}</dd></div></dl></div> :
        <Empty title="No neighborhood to display" detail="Select a refinement event to inspect affected rows and variables."/>}
    </Panel></div>
  </>
}

export function Certificates({problem,job,result,onError}: {problem?: Problem; job?: Job; result?: Result; onError: (message:string)=>void}) {
  const [exact,setExact] = useState(false)
  const [checked,setChecked] = useState<{status:string; method:string}>()
  const [busy,setBusy] = useState(false)
  const doc = result?.certificate
  return <><PageHead title="Certificate inspector" detail="Review full-problem verification and independently check a portable certificate."
    actions={doc && job && <a className="button" href={'/api/solver/'+job.id+'/certificate'} download="certa-certificate.json">
      <ArrowDownToLine size={16}/> Download certificate</a>}/>
    <div className="columns"><Panel title="Run certificate" action={doc && <Badge status={doc.status}/>}>
      {doc ? <div className="panel-body"><div className="field">Original problem hash<code className="break">{doc.problem_hash}</code></div>
        <div className="field">Method<strong>{result?.verification?.method || 'Independent verification'}</strong></div>
        <dl className="grid-facts">
          {Object.entries(doc.metrics ?? {}).filter(([key])=> !['primal_merit','merit'].includes(key)).map(([key,value])=><div key={key}>
            <dt>{statusText(key)}</dt><dd>{typeof value === 'number' ? fmt(value,6) : value}</dd></div>)}
          <div><dt>Verification time</dt><dd>{seconds(result?.verification_seconds)}</dd></div>
          <div><dt>Precision</dt><dd>{doc.precision.toUpperCase()}</dd></div></dl>
        <details><summary>Tolerances and solution vectors</summary><pre>{JSON.stringify({
          tolerances:doc.tolerances, original_x:result?.solution?.x.slice(0,200), standard_y:doc.y.slice(0,200),
        },null,2)}</pre>{((result?.solution?.x.length ?? 0) > 200 || doc.y.length > 200) &&
          <p className="muted">Showing the first 200 elements per vector. The downloaded certificate contains the full standard-form vectors.</p>}</details>
      </div> : <Empty title="No certificate available" detail="Open a completed solver run to inspect its certificate."/>}
    </Panel><Panel title="Independent verification" action={<ShieldCheck size={18} className="muted"/>}>
      <div className="panel-body"><p className="muted">Select the original LP in the workspace, then upload its certificate.</p>
        <label className="field">Selected LP<strong>{problem?.name ?? 'No LP selected'}</strong></label>
        <label className="toggle"><input type="checkbox" checked={exact} onChange={e=>setExact(e.target.checked)}/> Exact rational check</label>
        <label className="field">Certificate file<input type="file" accept=".json" disabled={!problem || busy} onChange={async e=>{
          const input = e.target, file = input.files?.[0]; if (!file || !problem) return
          setBusy(true); setChecked(undefined); onError('')
          try {setChecked(await post('/certificates/verify',{problem_id:problem.id,certificate:JSON.parse(await file.text()),exact}))}
          catch (error) {onError((error as Error).message)}
          finally {setBusy(false); input.value=''}
        }}/></label>
        {checked && <div className="detail-banner"><Badge status={checked.status}/><p>{checked.method}</p></div>}
        {busy && <p className="muted">Verifying certificate…</p>}
      </div>
    </Panel></div>
  </>
}

export function Benchmarks({job,report,problem,onRun,onCancel,onError}: {job?: Job; report?: Report; problem?: Problem;
  onRun:(job:Job)=>void; onCancel:()=>void; onError:(message:string)=>void}) {
  const [repeats,setRepeats] = useState(2)
  const [selected,setSelected] = useState('')
  const [starting,setStarting] = useState(false)
  return <><PageHead title="Benchmark comparison" detail="Compare fixed and adaptive strategies on the same LP."
    actions={job && report && <><a className="button" download href={'/api/experiments/'+job.id+'/export?format=csv'}>
      <ArrowDownToLine size={16}/> CSV</a><a className="button" download href={'/api/experiments/'+job.id+'/export'}>JSON</a></>}/>
    <Panel title="Experiment configuration" action={<Badge status={job?.status}/>}>
      <form className="panel-body" onSubmit={async e=>{e.preventDefault(); if(!problem||starting)return
        setStarting(true); onError('')
        try {onRun(await post<Job>('/benchmarks/run',{problem_id:problem.id,repeats,config:{time_limit:2,max_iterations:12000}}))}
        catch(error) {onError((error as Error).message)} finally {setStarting(false)}
      }}>
        <div className="form-grid"><label className="field">Selected problem<strong>{problem?.name ?? 'Select an LP in the workspace'}</strong></label>
          <label className="field">Repeated runs<input type="number" min="1" max="5" value={repeats} required onChange={e=>setRepeats(+e.target.value)}/></label>
          <label className="field">Per-run budget<strong>2 seconds · 12,000 iterations</strong></label></div>
        <div className="actions">{running(job?.status) ? <button type="button" className="button" onClick={onCancel}><CircleStop size={16}/>Cancel benchmark</button>
          : <button className="button primary" disabled={!problem || starting}><Play size={16}/>Run benchmark</button>}</div>
      </form>
    </Panel>
    <Panel title="Measured performance" action={report?.median_paired_cpu_speedup != null &&
      <span className="status good">Paired CPU speedup {fmt(report.median_paired_cpu_speedup)}×</span>}>
      {report ? <><div className="benchmark-bars">{report.summary.filter(r=>r.median_seconds!=null).map(row=><div key={row.variant}>
        <span>{row.variant}</span><div className="bar"><i style={{width:`${100*(row.median_seconds ?? 0)/Math.max(1e-9,...report.summary.map(r=>r.median_seconds ?? 0))}%`}}/></div>
        <strong>{seconds(row.median_seconds)}</strong></div>)}</div>
        <div className="table-wrap"><table><thead><tr><th>Configuration</th><th>Verified / available</th><th>Median runtime</th><th>MAD</th><th>Success rate</th></tr></thead>
          <tbody>{report.summary.map(row=><tr key={row.variant}><td>{row.variant}</td><td>{row.verified} / {row.available}</td>
            <td>{seconds(row.median_seconds)}</td><td>{seconds(row.mad_seconds)}</td><td>{percent(row.success_rate)}</td></tr>)}</tbody></table></div></>
        : <Empty title="No measurements available" detail="Run a benchmark or open an experiment from history."/>}
    </Panel>
    {report && <Panel title="Individual runs" action={<select aria-label="Filter by configuration" value={selected}
      onChange={e=>setSelected(e.target.value)}><option value="">All configurations</option>
      {report.summary.map(s=><option key={s.variant}>{s.variant}</option>)}</select>}>
      <div className="table-wrap"><table><thead><tr><th>Configuration</th><th>Repeat</th><th>Status</th><th>Runtime</th><th>Gap</th><th>Refinements</th><th>Escalations</th></tr></thead>
        <tbody>{report.records.filter(r=>!selected||r.variant===selected).map((row,i)=><tr key={i}><td>{row.variant}</td>
          <td>{row.repeat + 1}</td><td><Badge status={row.status}/></td><td>{seconds(row.runtime)}</td><td>{fmt(row.relative_gap)}</td>
          <td>{row.refinements}</td><td>{row.precision_escalations}</td></tr>)}</tbody></table></div>
    </Panel>}
  </>
}

export function History({jobs,problems,onOpen}: {jobs:Job[]; problems:Problem[]; onOpen:(job:Job)=>void}) {
  const [kind,setKind] = useState('all')
  const selected = jobs.filter(r=>kind==='all'||r.kind===kind)
  return <><PageHead title="Experiment history" detail="Reopen solver runs and benchmark reports stored on this machine."/>
    <Panel title="Saved experiments" action={<select aria-label="Filter by experiment kind" value={kind} onChange={e=>setKind(e.target.value)}>
      <option value="all">All experiments</option><option value="solver">Solver runs</option><option value="benchmark">Benchmarks</option></select>}>
      {selected.length ? <div className="table-wrap"><table><thead><tr><th>Problem</th><th>Type</th><th>Status</th><th>Started</th><th>Runtime</th><th/></tr></thead>
        <tbody>{selected.map(job=><tr key={job.id}><td>{problems.find(p=>p.id===job.problem_id)?.name ?? job.problem_id.slice(0,8)}</td>
          <td>{statusText(job.kind)}</td><td><Badge status={job.status}/></td><td>{new Date(job.created).toLocaleString()}</td>
          <td>{seconds(job.runtime)}</td><td><button className="button small" onClick={()=>onOpen(job)}>Open</button></td></tr>)}</tbody></table></div>
        : <Empty title="No matching experiments" detail="Submitted solver runs and benchmarks appear here."/>}
    </Panel></>
}

export function CompactHistory({jobs,problems,onOpen,onBrowse}: {jobs:Job[]; problems:Problem[]; onOpen:(job:Job)=>void; onBrowse:()=>void}) {
  return <Panel title="Recent experiments" action={<button className="link-button" onClick={onBrowse}>View history <span>↗</span></button>}>
    {jobs.length ? <div className="list">{jobs.slice(0,5).map(job=><button key={job.id} onClick={()=>onOpen(job)}>
      <FileCheck2 size={17} className={verified(job.status)?'green':'muted'}/><strong>{problems.find(p=>p.id===job.problem_id)?.name ?? statusText(job.kind)}</strong>
      <small>{statusText(job.status)}</small></button>)}</div> :
      <Empty title="No experiments yet" detail="Completed and active experiments will appear here."/>}
  </Panel>
}

