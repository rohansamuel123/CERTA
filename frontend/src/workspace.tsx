import { useRef, useState, type FormEvent } from 'react'
import { ArrowUpRight, CircleStop, FileCode2, FileUp, FlaskConical, Play, Settings2 } from 'lucide-react'
import { Badge, Empty, fmt, PageHead, Panel, percent, running, Sparsity } from './components'
import type { Job, Problem, Result } from './types'

export const families = ['sparse', 'large', 'ill-conditioned', 'degenerate', 'dependent', 'block',
  'localized', 'nearly-infeasible', 'infeasible', 'unbounded']
const names: Record<string, string> = {
  sparse:'Well-conditioned sparse', large:'Large sparse', 'ill-conditioned':'Ill-conditioned', degenerate:'Degenerate',
  dependent:'Nearly dependent constraints', block:'Block structured', localized:'Localized numerical difficulty',
  'nearly-infeasible':'Near nonnegativity boundary', infeasible:'Provably infeasible', unbounded:'Provably unbounded',
}
const example = JSON.stringify({name:'Transport allocation', A:[[1,1,0,0],[0,0,1,1],[1,0,1,0],[0,1,0,1]],
  b:[5,5,6,4], c:[1,4,3,2]}, null, 2)

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, init)
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new Error(typeof payload?.detail === 'string' ? payload.detail
      : Array.isArray(payload?.detail) ? payload.detail.map((error:{msg:string}) => error.msg).join(', ')
      : 'Request failed (' + response.status + ')')
  }
  return response.json() as Promise<T>
}

export const post = <T,>(path: string, data: unknown): Promise<T> => api(path, {method:'POST',
  headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)})

export function ProblemPreview({problem, result}: {problem?: Problem; result?: Result}) {
  return <Panel title="Problem statistics" action={<FileCode2 size={17} className="muted"/>}>
    {problem ? <div className="problem-preview">
      <div className="problem-title"><strong>{problem.name}</strong><small className="mono">{problem.hash.slice(0,16)}</small></div>
      <dl className="grid-facts">
        <div><dt>Constraints</dt><dd>{fmt(problem.rows)}</dd></div><div><dt>Variables</dt><dd>{fmt(problem.variables)}</dd></div>
        <div><dt>Nonzeros</dt><dd>{fmt(problem.nonzeros)}</dd></div><div><dt>Density</dt><dd>{percent(problem.density)}</dd></div>
        <div><dt>Coefficient range</dt><dd>{fmt(problem.coefficient_range)}</dd></div>
        <div><dt>Known objective</dt><dd>{fmt(problem.generator?.known_objective)}</dd></div>
      </dl>
      <Sparsity problem={problem}/>
      {result?.problem.preprocessing && <p className="muted">Presolve removed {result.problem.preprocessing.removed_row_count} rows.
        Scaled coefficient range {fmt(result.problem.preprocessing.scaled.coefficient_range)}.</p>}
    </div> : <Empty title="No problem selected" detail="Upload, generate, or select a linear program."/>}
  </Panel>
}

type InputProps = {problem?: Problem; problems: Problem[]; onProblem: (problem: Problem) => void;
  onError: (message: string) => void}
export function Workspace({problem, problems, onProblem, onError, job, result, onRun, onCancel,
  onLab, cuda}: InputProps & {job?: Job; result?: Result; onRun: (job:Job) => void; onCancel: () => void;
    onLab: () => void; cuda: boolean}) {
  const [mode,setMode] = useState('upload')
  const [source,setSource] = useState(example)
  const [busy,setBusy] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  const [settings,setSettings] = useState({backend:'auto', strategy:'adaptive', precision:'auto', time_limit:15,
    max_iterations:20000, memory_mb:512, graph:true, adaptive_precision:true, recovery:true, preprocessing:true, averaging:true})
  const [tolerances,setTolerances] = useState({primal:1e-6, dual:1e-6, gap:1e-6, nonnegative:1e-8, absolute:1e-8})
  const [launching,setLaunching] = useState(false)
  async function upload(content: File | string, name: string) {
    setBusy(true); onError('')
    try {onProblem(await api<Problem>('/problems/upload?filename=' + encodeURIComponent(name), {method:'POST',body:content}))}
    catch (error) {onError((error as Error).message)}
    finally {setBusy(false)}
  }
  async function launch(event: FormEvent) {
    event.preventDefault()
    if (!problem || launching) return
    setLaunching(true); onError('')
    try {onRun(await post<Job>('/solver/start', {problem_id:problem.id, config:settings, tolerances}))}
    catch (error) {onError((error as Error).message)}
    finally {setLaunching(false)}
  }
  return <><PageHead title="Optimization workspace" detail="Load a continuous LP and configure a solver run."
    actions={<Badge status={job?.status}/>}/>
    <div className="columns"><Panel title="Problem input" action={<button className="button small" onClick={onLab}>
      <FlaskConical size={15}/> Generate synthetic LP</button>}>
      <div className="panel-body"><div className="tabs">
        {['upload','manual','saved'].map(tab => <button key={tab} onClick={() => setMode(tab)}
          className={mode === tab ? 'selected' : ''}>{({upload:'Upload file',manual:'Manual JSON',saved:'Saved problems'})[tab]}</button>)}
      </div>
      {mode === 'upload' && <div className="upload"
        onDragOver={event => event.preventDefault()} onDrop={event => {event.preventDefault()
          const chosen = event.dataTransfer.files[0]; if (chosen && !busy) void upload(chosen,chosen.name)}}>
        <FileUp size={26}/><strong>{busy ? 'Validating problem' : 'Drop a JSON or MPS file'}</strong>
        <small>Continuous linear programs · up to 16 MiB</small>
        <button disabled={busy} className="button" onClick={() => file.current?.click()}>Browse files</button>
        <input ref={file} hidden type="file" accept=".json,.mps" onChange={event => {
          const chosen = event.target.files?.[0]; if (chosen) void upload(chosen,chosen.name); event.target.value = ''
        }}/>
      </div>}
      {mode === 'manual' && <div className="manual"><label htmlFor="manual-lp">Linear program as JSON</label>
        <textarea spellCheck={false} id="manual-lp" value={source} onChange={event => setSource(event.target.value)}/>
        <button className="button" disabled={busy} onClick={() => void upload(source,'manual.json')}>Validate problem</button></div>}
      {mode === 'saved' && (problems.length ? <label className="field">Saved problems
        <select value={problem?.id ?? ''} onChange={e => {const chosen=problems.find(p=>p.id===e.target.value); if(chosen) onProblem(chosen)}}>
          <option value="">Select a problem</option>{problems.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
        : <Empty title="No saved problems" detail="Validated uploads and generated instances appear here."/>)}
      </div></Panel><ProblemPreview problem={problem} result={result}/></div>
    <Panel title="Solver configuration" action={<Settings2 size={17} className="muted"/>}>
      <form className="panel-body" onSubmit={launch}>
        <div className="form-grid">
          <label className="field">Compute backend<select value={settings.backend} onChange={e=>setSettings({...settings,backend:e.target.value})}>
            <option value="auto">Automatic</option><option value="cpu">CPU</option><option value="python">Python reference</option>
            <option value="cuda" disabled={!cuda}>CUDA {!cuda && '· unavailable'}</option></select></label>
          <label className="field">Solving strategy<select value={settings.strategy} onChange={e=>setSettings({...settings,strategy:e.target.value})}>
            <option value="adaptive">CERTA adaptive</option><option value="fixed">Fixed PDHG</option>
            <option value="fixed-switch" disabled={!cuda}>Fixed CUDA switch</option></select></label>
          <label className="field">Precision<select value={settings.precision} onChange={e=>setSettings({...settings,precision:e.target.value})}>
            <option value="auto">Automatic</option><option value="fp32">FP32</option><option value="fp64">FP64</option></select></label>
          {([['time_limit','Time budget (seconds)',120],['max_iterations','Iteration limit',250000],['memory_mb','Memory budget (MiB)',2048]] as const)
            .map(([key,label,max])=><label key={key} className="field">{label}<input type="number" min="1" max={max} required
              value={settings[key]} onChange={e=>setSettings({...settings,[key]:+e.target.value})}/></label>)}
          {(Object.keys(tolerances) as (keyof typeof tolerances)[]).map(key=><label key={key} className="field">
            {({primal:'Primal tolerance',dual:'Dual tolerance',gap:'Gap tolerance',nonnegative:'Bound tolerance',absolute:'Absolute tolerance'})[key]}
            <input type="number" step="any" min="0.000000000000001" required value={tolerances[key]}
              onChange={e=>setTolerances({...tolerances,[key]:+e.target.value})}/></label>)}
        </div>
        <div className="checks">{([['graph','Graph refinement'],['adaptive_precision','Adaptive precision'],
          ['recovery','Numerical recovery'],['preprocessing','Sparse preprocessing'],['averaging','Ergodic averaging']] as const)
          .map(([key,label])=><label key={key}><input type="checkbox" checked={settings[key]}
            onChange={e=>setSettings({...settings,[key]:e.target.checked})}/>{label}</label>)}</div>
        <div className="actions">{running(job?.status) ? <button type="button" className="button" onClick={onCancel}>
          <CircleStop size={16}/> Cancel run</button> : <button className="button primary" disabled={!problem || launching}>
            <Play size={16}/> {launching ? 'Starting…' : 'Start optimization'}</button>}</div>
      </form>
    </Panel>
  </>
}

export function Lab({problem,onProblem,onError,onWorkspace,onBenchmark}: InputProps & {
  onWorkspace: () => void; onBenchmark: () => void
}) {
  const [settings,setSettings] = useState({rows:24,variables:40,density:0.08,seed:17,spread:6,family:'sparse'})
  const [busy,setBusy] = useState(false)
  async function generate(event: FormEvent) {
    event.preventDefault(); setBusy(true); onError('')
    try {onProblem(await post<Problem>('/problems/generate',settings))}
    catch (error) {onError((error as Error).message)}
    finally {setBusy(false)}
  }
  return <><PageHead title="Numerical failure laboratory" detail="Generate repeatable sparse LPs with controlled numerical structure."/>
    <div className="columns"><Panel title="Synthetic instance" action={<FlaskConical size={17} className="muted"/>}>
      <form className="panel-body" onSubmit={generate}>
        <label className="field">Problem family<select value={settings.family} onChange={e=>setSettings({...settings,family:e.target.value})}>
          {families.map(value=><option value={value} key={value}>{names[value]}</option>)}</select></label>
        <div className="form-grid">
          {([['rows','Constraints',100000,1,1],['variables','Variables',100000,1,1],
            ['density','Requested density',1,0.000001,'any'],['seed','Random seed',4294967295,0,1],
            ['spread','Coefficient spread (decades)',12,0,1]] as const).map(([key,label,max,min,step])=>
              <label key={key} className="field">{label}<input type="number" min={min} max={max} step={step} required
                value={settings[key]} onChange={e=>setSettings({...settings,[key]:+e.target.value})}/></label>)}
        </div>
        <div className="actions"><button className="button primary" disabled={busy}><FlaskConical size={16}/>
          {busy ? 'Generating…' : 'Generate problem'}</button></div>
      </form></Panel><ProblemPreview problem={problem?.generator ? problem : undefined}/></div>
    {problem?.generator && <div className="actions"><button className="button" onClick={onWorkspace}>Open in workspace <ArrowUpRight size={15}/></button>
      <button className="button" onClick={onBenchmark}>Compare solver configurations <ArrowUpRight size={15}/></button></div>}
  </>
}

