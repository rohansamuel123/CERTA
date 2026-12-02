"""Command line entry point for solving, generating and independent verification."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

from .benchmark import FAMILIES, generate, machine, plot_results, run_suite, to_csv, to_markdown
from .model import read_problem
from .quality import Tolerances
from .solver import Config, VERIFIED, solve
from .verify import verify


def write_json(path, data):
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path:
        Path(path).write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="certa", description="Certificate-Guided Adaptive Optimization")
    commands = parser.add_subparsers(dest="command", required=True)
    solve_args = commands.add_parser("solve", help="Solve a JSON or MPS problem")
    solve_args.add_argument("problem")
    solve_args.add_argument("--backend", default="auto", choices=["auto", "cpu", "python", "cuda"])
    solve_args.add_argument("--strategy", default="adaptive", choices=["adaptive", "fixed", "fixed-switch"])
    solve_args.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp64"])
    solve_args.add_argument("--time-limit", type=float, default=15)
    solve_args.add_argument("--max-iterations", type=int, default=20000)
    solve_args.add_argument("--tolerance", type=float, default=1e-6)
    solve_args.add_argument("--certificate")
    solve_args.add_argument("--warm-start", help="Use standard-form vectors from a certificate for this LP")
    solve_args.add_argument("--output")
    verify_args = commands.add_parser("verify", help="Verify against the original problem")
    verify_args.add_argument("problem")
    verify_args.add_argument("certificate")
    verify_args.add_argument("--exact", action="store_true")
    generator = commands.add_parser("generate", help="Generate a seeded sparse LP")
    generator.add_argument("--variables", type=int, default=40)
    generator.add_argument("--constraints", type=int, default=24)
    generator.add_argument("--density", type=float, default=0.08)
    generator.add_argument("--seed", type=int, default=17)
    generator.add_argument("--family", choices=FAMILIES, default="sparse")
    generator.add_argument("--output")
    bench = commands.add_parser("benchmark", help="Run comparable solver strategies")
    bench.add_argument("--suite", choices=["synthetic", "netlib"], default="synthetic")
    bench.add_argument("--problem", action="append", default=[])
    bench.add_argument("--repeats", type=int, default=2)
    bench.add_argument("--time-limit", type=float, default=2)
    bench.add_argument("--output")
    bench.add_argument("--csv")
    bench.add_argument("--markdown")
    bench.add_argument("--plot", help="Export a PNG, PDF, or SVG using the optional plot dependency")
    bench.add_argument("--netlib-dir", help="Directory containing local Netlib MPS files")
    ablation = commands.add_parser("ablation", help="Benchmark parameters from JSON")
    ablation.add_argument("--config", required=True)
    ablation.add_argument("--output")
    commands.add_parser("system-info", help="Show executable solver capabilities")
    args = parser.parse_args(argv)
    try:
        if args.command == "system-info":
            write_json(None, machine())
        elif args.command == "generate":
            problem, meta = generate(args.constraints, args.variables, args.density, args.seed, args.family)
            write_json(args.output, {**problem.payload(), "generator": meta})
        elif args.command == "solve":
            config = Config(backend=args.backend, strategy=args.strategy, precision=args.precision,
                            time_limit=args.time_limit, max_iterations=args.max_iterations)
            problem = read_problem(args.problem)
            warm_start = None
            if args.warm_start:
                previous = json.loads(Path(args.warm_start).read_text(encoding="utf-8-sig"))
                verify(problem, previous)
                if previous["kind"] != "solution":
                    raise ValueError("Warm starts require a solution certificate")
                warm_start = tuple([float(Fraction(value)) for value in previous[key]] for key in ("x", "y"))
            result = solve(problem, config,
                           Tolerances(primal=args.tolerance, dual=args.tolerance, gap=args.tolerance),
                           warm_start=warm_start)
            if args.certificate and result["certificate"]:
                write_json(args.certificate, result["certificate"])
            write_json(args.output, result if args.output else {k: v for k, v in result.items()
                       if k not in {"certificate", "decisions", "trace", "graph", "solution"}})
            return 0 if result["status"] in VERIFIED else 1
        elif args.command == "verify":
            doc = json.loads(Path(args.certificate).read_text(encoding="utf-8-sig"))
            outcome = verify(read_problem(args.problem), doc, exact=args.exact)
            write_json(None, outcome)
            return 0 if outcome["status"] in VERIFIED else 1
        else:
            if args.command == "ablation":
                data = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
                problems = [generate(**problem) for problem in data.get("problems", [{}])]
                report = run_suite(problems, repeats=data.get("repeats", 2),
                                   config=Config(**data.get("solver", {})), tolerance=Tolerances(**data.get("tolerances", {})))
            else:
                if args.suite == "netlib" and not args.problem:
                    if not args.netlib_dir:
                        raise ValueError("Provide local Netlib MPS files with --problem or --netlib-dir")
                directory = Path(args.netlib_dir) if args.netlib_dir else None
                files = list(args.problem)
                if directory:
                    if not directory.is_dir():
                        raise ValueError("Netlib directory does not exist")
                    files.extend(str(path) for path in sorted(directory.glob("*"))
                                 if path.is_file() and path.suffix.lower() == ".mps")
                if args.suite == "netlib" and not files:
                    raise ValueError("No Netlib MPS files found")
                problems = [(read_problem(file), {"family": args.suite}) for file in files]
                problems = problems or [generate(family=family) for family in ("sparse", "localized", "degenerate")]
                report = run_suite(problems, repeats=args.repeats, config=Config(time_limit=args.time_limit))
                if args.csv:
                    Path(args.csv).write_text(to_csv(report), encoding="utf-8")
                if args.markdown:
                    Path(args.markdown).write_text(to_markdown(report), encoding="utf-8")
                if args.plot:
                    try:
                        plot_results(report, args.plot)
                    except ImportError as error:
                        raise ValueError("Plot export requires the optional matplotlib dependency") from error
            write_json(args.output, report)
        return 0
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"certa: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

