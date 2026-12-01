export type Problem = {
  id: string; name: string; hash: string; rows: number; variables: number; nonzeros: number;
  density: number; sparsity: number; coefficient_range: number | null; source: string;
  sparsity_sample: number[][]; generator?: {family: string; seed: number; known_objective: number | null};
}
export type Metric = {
  iteration: number; elapsed: number; primal_objective: number; dual_objective: number;
  primal_residual: number; dual_residual: number; original_primal_residual: number;
  absolute_gap: number; relative_gap: number; bound_violation: number; complementarity: number;
  merit: number; batch_seconds: number; precision: string; backend: string;
  action: string; verification_status: string;
}
export type Job = {
  id: string; kind: 'solver' | 'benchmark'; problem_id: string; status: string; created: string;
  finished: string | null; runtime: number | null; iterations: number | null; latest?: Metric;
}
export type Decision = {
  iteration: number; action: string; reason: string; elapsed?: number; confidence?: number;
  convergence_rate?: number; merit_before?: number; merit_after?: number; precision?: string;
  observed_seconds?: number; improvement?: number; estimates?: Record<string, {
    seconds: number; score: number; eligible: boolean; reason: string;
  }>;
}
export type GraphEvent = {
  iteration: number; rows: number[]; variables: number[]; seeds: number[]; edges: number[][];
  accepted: boolean; merit_before: number; merit_after: number | null; reduction: number;
  selection_seconds: number; correction_seconds?: number;
}
export type Certificate = {
  status: string; created_at: string; problem_hash: string; kind: string; precision: string;
  tolerances: Record<string, number>; metrics: Partial<Metric> | null; x: Array<number|string>; y: Array<number|string>;
}
export type Result = {
  status: string; detail: string; backend: string; fallback: string | null; runtime: number;
  precision: string; iterations: number; trace: Metric[]; graph: GraphEvent[]; decisions: Decision[];
  certificate: Certificate | null; solution?: {x: number[]}; metrics: Metric | null;
  verification?: {status: string; method: string};
  verification_seconds: number; problem: Problem & {preprocessing?: {
    removed_row_count: number; scaled: {coefficient_range: number | null}; variable_transforms: Record<string, number>;
  }};
}
export type Report = {
  median_paired_cpu_speedup: number | null;
  summary: {variant: string; runs: number; available: number; verified: number; median_seconds: number | null;
    mad_seconds: number | null; success_rate: number | null}[];
  records: {variant: string; problem: string; repeat: number; status: string; runtime: number | null;
    relative_gap?: number; precision_escalations: number; refinements: number}[];
}
export type System = {system: string; processor: string; python: string; numpy: string; scipy: string;
  backends: {python: boolean; native_cpu: boolean; cuda: boolean};
  gpu?: {name: string; memory_mib: number; driver: string}[];
  physical_memory_bytes?: number;
}

