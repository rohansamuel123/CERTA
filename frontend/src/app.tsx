import { useEffect, useState } from 'react'
import { Activity, ArrowDownToLine, ArrowRight, BookOpen, ChartNoAxesColumnIncreasing, ChevronsUpDown, CircuitBoard,
  Clock3, Cpu, ExternalLink, FlaskConical, GitBranch, History as HistoryIcon, LayoutDashboard, Menu,
  Moon, Network, Plus, Settings, ShieldCheck, SlidersHorizontal, Sun, Workflow, X } from 'lucide-react'
import { Architecture, Badge, Empty, fmt, MonitorChart, PageHead, Panel, percent, running, seconds } from './components'
import { Benchmarks, Certificates, CompactHistory, Decisions, GraphExplorer, History, Live } from './research'
import { api, Lab, Workspace } from './workspace'
import type { Decision, GraphEvent, Job, Metric, Problem, Report, Result, System } from './types'

const navigation = [
  {title:'Workspace',items:[
    ['overview','Overview',LayoutDashboard],['workspace','Optimization workspace',SlidersHorizontal],
    ['live','Live solver monitor',Activity],['decisions','Adaptive decisions',GitBranch],
    ['graph','Graph refinement',Network],['certificates','Certificate inspector',ShieldCheck]]},
  {title:'Research',items:[
    ['lab','Numerical failure lab',FlaskConical],['benchmarks','Benchmark comparison',ChartNoAxesColumnIncreasing],
    ['complexity','Algorithm complexity',Workflow],['history','Experiment history',HistoryIcon]]},
  {title:'System',items:[['settings','System settings',Settings],['docs','Documentation',BookOpen]]},
] as const
type View = typeof navigation[number]['items'][number][0]
type Summary = {experiments:number; verified:number; verification_rate:number|null; average_runtime:number|null}
const views = navigation.flatMap(group=>group.items as readonly (readonly [View,string,typeof Activity])[])
const hashView = (): View => {
  const id = location.hash.slice(1)
  return views.find(([value])=>value===id)?.[0] ?? 'overview'
}
const bounded = <T,>(items:T[], item:T) => items.length < 12000 ? [...items,item] : items

export default function App() {
  const [view,setView] = useState<View>(hashView)
  const [theme,setTheme] = useState(()=>localStorage.getItem('certa-theme') ?? 'dark')
  const [mobile,setMobile] = useState(false)
  const [error,setError] = useState('')
  const [online,setOnline] = useState(false)
  const [system,setSystem] = useState<System>()
  const [problems,setProblems] = useState<Problem[]>([])
  const [problem,setProblem] = useState<Problem>()
  const [history,setHistory] = useState<Job[]>([])
  const [summary,setSummary] = useState<Summary>()
  const [job,setJob] = useState<Job>()
  const [result,setResult] = useState<Result>()
  const [report,setReport] = useState<Report>()
  const [trace,setTrace] = useState<Metric[]>([])
  const [decisions,setDecisions] = useState<Decision[]>([])
  const [graphs,setGraphs] = useState<GraphEvent[]>([])
  const selectedId = job?.id
  const selectedKind = job?.kind
  useEffect(()=>{
    const sync=()=>{setView(hashView()); setMobile(false); window.scrollTo({top:0})}
    window.addEventListener('hashchange',sync)
    return ()=>window.removeEventListener('hashchange',sync)
  },[])
  useEffect(()=>{document.documentElement.dataset.theme=theme; localStorage.setItem('certa-theme',theme)},[theme])

  function navigate(next:View) {
    setView(next); location.hash=next; setMobile(false); window.scrollTo({top:0})
  }

  async function refresh() {
    try {
      const [host,saved,runs,totals] = await Promise.all([
        api<System>('/system/info'),api<Problem[]>('/problems'),api<Job[]>('/experiments'),api<Summary>('/experiments/summary'),
      ])
      setSystem(host); setProblems(saved); setHistory(runs); setSummary(totals); setOnline(true)
    } catch (problem) {setOnline(false); setError((problem as Error).message)}
  }
  useEffect(()=>{void refresh()},[])

  function selectProblem(next:Problem) {
    setProblem(next)
    setProblems(items=>[next,...items.filter(item=>item.id!==next.id)])
  }

  async function openJob(next:Job) {
    if (next.id !== selectedId) {
      setResult(undefined); setReport(undefined); setTrace([]); setDecisions([]); setGraphs([])
    }
    setError(''); setJob(next); navigate(next.kind==='benchmark'?'benchmarks':'live')
    if (!next.problem_id || next.problem_id === problem?.id) return
    const existing = problems.find(item=>item.id===next.problem_id)
    if (existing) setProblem(existing)
    else {
      try {selectProblem(await api<Problem>('/problems/'+next.problem_id))}
      catch (error) {setError((error as Error).message)}
    }
  }

  useEffect(()=>{
    if (!selectedId || !selectedKind) return
    let disposed = false, finished = false
    const eventSource = new EventSource('/api/solver/'+selectedId+'/events')
    const updateDecision = (next:Decision) => setDecisions(items=>{
      const index=items.findIndex(item=>item.iteration===next.iteration&&item.action===next.action)
      if(index<0)return bounded(items,next)
      const updated=items.slice(); updated[index]=next; return updated
    })
    const event = <T,>(name:string,receive:(next:T)=>void) => eventSource.addEventListener(name,message=>{
      if(!disposed) receive(JSON.parse((message as MessageEvent).data))
    })
    event<Metric>('metric',next=>setTrace(items=>bounded(items,next)))
    event<Decision>('decision',updateDecision)
    event<GraphEvent>('graph',next=>setGraphs(items=>bounded(items,next)))
    async function reconcile() {
      if(disposed || finished)return
      try {
        const next = await api<Job>('/solver/'+selectedId+'/status')
        if(disposed || finished)return
        setJob(next)
        if(running(next.status))return
        finished=true
        eventSource.close()
        if(next.status!=='FAILED' && next.status!=='INTERRUPTED') {
          if(selectedKind==='solver') {
            const data = await api<Result>('/solver/'+selectedId+'/result')
            if(!disposed) {setResult(data);setTrace(data.trace);setDecisions(data.decisions);setGraphs(data.graph)}
          } else {
            const data = await api<{report:Report}>('/benchmarks/'+selectedId)
            if(!disposed) setReport(data.report)
          }
        }
        void refresh()
      } catch(error) {if(!disposed) setError((error as Error).message)}
    }
    event<Job>('finished',()=>void reconcile())
    void reconcile()
    const timer=window.setInterval(()=>void reconcile(),750)
    return ()=>{disposed=true;eventSource.close();window.clearInterval(timer)}
  },[selectedId,selectedKind])

  async function cancel() {
    if(!job)return
    try {await api('/solver/'+job.id+'/cancel',{method:'POST'})}
    catch(error) {setError((error as Error).message)}
  }

  const props={problem, problems, onProblem:selectProblem, onError:setError}
  const label=views.find(([value])=>value===view)?.[1]
  const toggleTheme=()=>setTheme(theme==='dark'?'light':'dark')
  return <div className="app">
    <aside className={'sidebar '+(mobile?'open':'')}>
      <button className="brand" onClick={()=>navigate('overview')} aria-label="CERTA overview">
        <span className="brand-icon"><CircuitBoard size={22}/></span><span><strong>CERTA</strong><small>OPTIMIZATION CONSOLE</small></span>
      </button>
      <nav aria-label="Main navigation">{navigation.map(group=><div className="nav-group" key={group.title}>
        <p>{group.title}</p>{group.items.map(([key,title,Icon])=><button key={key} onClick={()=>navigate(key)}
          aria-current={view===key?'page':undefined} className={view===key?'selected':''}><Icon size={17}/><span>{title}</span></button>)}
      </div>)}</nav>
      <div className="sidebar-foot"><span className={'connection-dot '+(online?'online':'')}/>
        <span><strong>{online?'Local engine online':'Engine disconnected'}</strong><small>{system?.backends.cuda?'CUDA execution enabled':'CPU execution'}</small></span>
        <ChevronsUpDown size={14} className="muted"/>
      </div>
    </aside>
    {mobile && <button className="scrim" aria-label="Close navigation" onClick={()=>setMobile(false)}/>}
    <div className="main">
      <header className="topbar">
        <div className="breadcrumbs"><button className="icon-button menu-toggle" aria-label="Open navigation" onClick={()=>setMobile(!mobile)}><Menu size={20}/></button>
          <span>CERTA</span><span className="muted">/</span><strong>{label}</strong></div>
        <div className="top-actions"><span className="connection"><i className={'connection-dot '+(online?'online':'')}/>
          {online?'Connected':'Disconnected'}</span>
          <button className="icon-button" onClick={toggleTheme} aria-label={'Switch to '+(theme==='dark'?'light':'dark')+' theme'}>
            {theme==='dark'?<Sun size={18}/>:<Moon size={18}/>}</button>
        </div>
      </header>
      <main className="content">
        {error && <div className="alert" role="alert"><span>{error}</span><button className="icon-button" aria-label="Dismiss error" onClick={()=>setError('')}><X size={16}/></button></div>}
        {view==='overview' && <Overview system={system} summary={summary} history={history} problems={problems} trace={trace} job={job} report={report}
          onOpen={job=>void openJob(job)} navigate={navigate}/>}
        {view==='workspace' && <Workspace {...props} job={job?.kind==='solver'?job:undefined}
          result={job?.problem_id===problem?.id?result:undefined} onLab={()=>navigate('lab')} onRun={job=>void openJob(job)}
          onCancel={()=>void cancel()} cuda={!!system?.backends.cuda}/>}
        {view==='lab' && <Lab {...props} onWorkspace={()=>navigate('workspace')} onBenchmark={()=>navigate('benchmarks')}/>}
        {view==='live' && <Live job={job?.kind==='solver'?job:undefined} result={result} trace={trace} onCancel={()=>void cancel()}/>}
        {view==='decisions' && <Decisions items={decisions}/>}
        {view==='graph' && <GraphExplorer items={graphs}/>}
        {view==='certificates' && <Certificates job={job} problem={problem} result={result} onError={setError}/>}
        {view==='benchmarks' && <Benchmarks job={job?.kind==='benchmark'?job:undefined} report={report} problem={problem}
          onRun={job=>void openJob(job)} onCancel={()=>void cancel()} onError={setError}/>}
        {view==='history' && <History jobs={history} problems={problems} onOpen={job=>void openJob(job)}/>}
        {view==='complexity' && <Complexity/>}
        {view==='settings' && <SystemSettings online={online} system={system} theme={theme} toggleTheme={toggleTheme} onRefresh={()=>void refresh()}/>}
        {view==='docs' && <Documentation/>}
        <footer><span>CERTA Research Console</span><span>Sparse linear programming · v0.1.0</span></footer>
      </main>
    </div>
  </div>
}

function Overview({system,summary,history,problems,trace,job,report,onOpen,navigate}: {
  system?:System; summary?:Summary; history:Job[]; problems:Problem[]; trace:Metric[]; job?:Job; report?:Report;
  onOpen:(job:Job)=>void; navigate:(view:View)=>void
}) {

  const tiles=[
    {label:'Experiments',value:fmt(summary?.experiments),caption:'Solver runs and benchmarks',icon:Activity,color:'purple'},
    {label:'Verified results',value:fmt(summary?.verified),caption:'Independent verification',icon:ShieldCheck,color:'green'},
    {label:'Verification rate',value:percent(summary?.verification_rate),caption:'Completed solver runs',icon:ChartNoAxesColumnIncreasing,color:'blue'},
    {label:'Average runtime',value:seconds(summary?.average_runtime),caption:'Measured solver wall time',icon:Clock3,color:'orange'},
  ]
  return <>
    <PageHead title="Overview" detail="Certificate-guided adaptive optimization for sparse linear programs."
      actions={<><button className="button" onClick={()=>navigate('lab')}><FlaskConical size={16}/> Generate problem</button>
        <button className="button primary" onClick={()=>navigate('workspace')}><Plus size={18}/> New optimization</button></>}/>
    <div className="system-strip"><span className="system-icon"><Cpu size={20}/></span><div>
      <strong>{system?.backends.cuda?'CUDA backend available':'CPU computation'}</strong>
      <span>{system?.gpu?.[0]?.name ?? system?.processor ?? 'Waiting for hardware information'}</span></div>
      <div className="system-right"><span><i className="connection-dot online"/>{system?.backends.native_cpu?'Native CPU':'Python CPU'}</span>
        <span><i className={'connection-dot '+(system?.backends.cuda?'online':'')}/>{system?.backends.cuda?'CUDA ready':'CUDA runtime unavailable'}</span>
        <button className="link-button" onClick={()=>navigate('settings')}>System details <ArrowRight size={14}/></button></div>
    </div>
    <div className="metric-grid overview-metrics">{tiles.map(tile=><div className="metric-card" key={tile.label}>
      <div><span>{tile.label}</span><i className={'tile-icon '+tile.color}><tile.icon size={17}/></i></div>
      <strong>{tile.value}</strong><small>{tile.caption}</small>
    </div>)}</div>
    <div className="overview-columns">
      <Panel title="Solver convergence" action={job?.kind==='solver'?<Badge status={job.status}/>:
        <span className="pill"><i className="connection-dot"/> No active run</span>}>
        <MonitorChart items={trace} log series={[
          {key:'primal_residual',label:'Primal residual',color:'#a38bfa'},{key:'dual_residual',label:'Dual residual',color:'#61a0ff'},
          {key:'relative_gap',label:'Absolute relative gap',color:'#53d8ae'}]}/>
      </Panel>
      <CompactHistory jobs={history} problems={problems} onOpen={onOpen} onBrowse={()=>navigate('history')}/>
    </div>
    <Architecture/>
    {report?.median_paired_cpu_speedup != null && <Panel title="Paired CPU benchmark">
      <div className="panel-body"><span className="mono">{fmt(report.median_paired_cpu_speedup)}×</span> median speedup on comparable verified runs.</div>
    </Panel>}
  </>
}

function Complexity() {
  const rows=[
    ['Sparse representation','O(z + m + n) space','CSR and CSC index and value arrays'],
    ['PDHG step','O(z + m + n)','Two sparse products and vector updates'],
    ['PDHG over k steps','O(k(z + m + n))','Excludes optional monitoring and preprocessing'],
    ['Graph conversion','O(z + m + n)','CSR-to-CSC adjacency conversion'],
    ['Graph selection','O(m log s + work on visited edges)','Top-s seed heap and capped traversal'],
    ['Selective correction','O(r(zₛ + mₛ + nₛ))','r reduced iterations, plus graph selection and sparse slicing'],
    ['Full verification','O(z + m + n)','Original-coordinate and reconstructed standard-form checks'],
  ]
  return <><PageHead title="Algorithm complexity" detail="Sparse work and storage costs for the implemented solver."/>
    <Panel title="Time and space complexity"><div className="panel-body"><p className="muted"><code>m</code> constraints,
      <code> n</code> variables, <code>z</code> nonzeros, <code>s</code> selected seeds.</p></div>
      <div className="table-wrap"><table><thead><tr><th>Operation</th><th>Cost</th><th>Implementation</th></tr></thead>
        <tbody>{rows.map(([name,cost,detail])=><tr key={name}><td>{name}</td><td className="mono">{cost}</td><td>{detail}</td></tr>)}</tbody></table></div>
    </Panel>
    <Panel title="Refinement acceptance"><div className="panel-body"><p>
      Selective refinement freezes variables outside the subproblem and includes every row incident to selected variables.
      CERTA reintegrates the reduced iterate and evaluates full-problem merit before accepting the correction.
      A separate verifier checks the original LP before reporting verified status.
    </p></div></Panel>
  </>
}

function SystemSettings({system,online,theme,toggleTheme,onRefresh}: {system?:System; online:boolean;
  theme:string;toggleTheme:()=>void;onRefresh:()=>void}) {
  return <><PageHead title="System settings" detail="Inspect executable backends and set dashboard appearance."
    actions={<button className="button" onClick={onRefresh}>Refresh system</button>}/>
    <div className="columns"><Panel title="System information">{system?<div className="panel-body"><dl className="grid-facts">
      <div><dt>Operating system</dt><dd>{system.system}</dd></div><div><dt>Processor</dt><dd>{system.processor||'—'}</dd></div>
      <div><dt>Python</dt><dd>{system.python}</dd></div><div><dt>SciPy</dt><dd>{system.scipy}</dd></div>
      <div><dt>Native CPU</dt><dd>{system.backends.native_cpu?'Available':'Unavailable'}</dd></div>
      <div><dt>CUDA runtime</dt><dd>{system.backends.cuda?'Available':'Unavailable'}</dd></div>
      <div><dt>Physical memory</dt><dd>{system.physical_memory_bytes?fmt(system.physical_memory_bytes/2**30)+' GiB':'—'}</dd></div>
      <div><dt>GPU</dt><dd>{system.gpu?.[0]?.name ?? '—'}</dd></div>
    </dl></div>:<Empty title="System data unavailable" detail={online?'Refresh capability information.':'Start the FastAPI service to connect the dashboard.'}/>}</Panel>
    <Panel title="Appearance"><div className="panel-body"><p>Current theme <strong>{theme}</strong></p>
      <button className="button" onClick={toggleTheme}>{theme==='dark'?<Sun size={16}/>:<Moon size={16}/>} Toggle theme</button></div></Panel></div>
  </>
}

function Documentation() {
  return <><PageHead title="Documentation" detail="Model formats, certificate semantics, and local interfaces."
    actions={<a className="button" href="/docs" target="_blank" rel="noreferrer"><ExternalLink size={16}/> API reference</a>}/>
    <div className="columns">
      <Panel title="Problem inputs"><div className="panel-body"><p>Use continuous MPS or JSON. A dense JSON instance includes
        <code> A</code>, <code>b</code>, and <code>c</code>. Sparse instances use <code>entries</code> with zero-based
        row, column, and coefficient triplets.</p><pre>{JSON.stringify({A:[[1,1]],b:[3],c:[1,2],direction:'min'},null,2)}</pre>
        <p>Optional fields include row senses, variable bounds, objective offset, and maximization.</p></div></Panel>
      <Panel title="Verification levels"><div className="panel-body">
        <p>Numerical verification applies the requested tolerances to reconstructed standard form and original LP constraints and bounds.</p>
        <p>Exact rational verification checks supported instances against the exact values represented by the stored binary64 coefficients.</p>
        <a className="button" href="/openapi.json" download="certa-openapi.json"><ArrowDownToLine size={16}/> OpenAPI JSON</a>
      </div></Panel>
    </div>
  </>
}

