# CERTA

Certificate-Guided Adaptive Optimization is a research solver for continuous sparse linear programs. It implements primal-dual hybrid gradient (PDHG), predictive action selection (CPAR), graph-based selective refinement (GSCR), and certificate-driven precision escalation (CAMP). A separate verifier reconstructs the standard-form LP from the original input and checks the candidate.

## Run the dashboard

Use Python 3.10 or newer and Node.js 22 on Windows or Linux.

```text
python -m pip install -e ".[test]"
cd frontend
npm ci
npm run build
cd ..
python -m uvicorn certa.api:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). The Optimization Workspace includes a ready-to-run transport problem under **Manual JSON**. The Numerical Failure Lab generates seeded instances. The live monitor, decision and graph explorers, certificate inspector, and benchmark comparison read actual run data. SQLite metadata and JSON artifacts are stored in `.certa/` by default. Set `CERTA_DATA_DIR` to use another directory. Run a single Uvicorn process per data directory.

For frontend development, run `npm run dev` inside `frontend/` and keep the API on port 8000. Vite proxies API calls.

## CPU and CUDA backends

The Python sparse implementation runs immediately after installation. Build the optional native C++17 backend with CMake.

```text
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
python -m certa.cli system-info
```

On Windows with MinGW, the same CPU library can also be built directly.

```text
g++ -std=c++17 -O3 -shared -static-libgcc -static-libstdc++ core/pdhg.cpp -o certa/certa_native.dll
```

For CUDA, use a CUDA toolkit with a supported host compiler. On the RTX 4050, select architecture 89. Substitute the architecture for other cards.

```text
cmake -S . -B build/cuda -DCERTA_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda --config Release
python -m certa.cli system-info
```

The CPU and CUDA libraries are built separately. On Windows the CUDA loader checks the toolkit's `CUDA_PATH/bin` and an optional absolute `CERTA_CUDA_DLL_DIR` for dependent DLLs. The system command and API distinguish the driver inventory from access to the built CUDA runtime. Run the GPU tests with strict mode enabled on a provisioned machine. [NVIDIA Windows CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/)

```powershell
$env:CERTA_REQUIRE_CUDA = '1'
python -m unittest discover -s tests -p test_cuda.py -v
```

On Linux, use `CERTA_REQUIRE_CUDA=1 python -m unittest discover -s tests -p test_cuda.py -v`. Strict mode fails if the CUDA binary or device is unavailable. For implementation details and the remaining hardware check, see [CUDA backend](docs/cuda.md).

## CLI

```text
python -m certa.cli solve examples/transport.json --backend cpu --certificate transport-cert.json
python -m certa.cli verify examples/transport.json transport-cert.json
python -m certa.cli solve examples/transport.json --warm-start transport-cert.json
python -m certa.cli generate --constraints 50 --variables 100 --seed 17 --output sample.json
python -m certa.cli benchmark --suite synthetic --repeats 2 --time-limit 0.5 --output results.json --csv results.csv
python -m certa.cli ablation --config examples/ablation.json --output ablation.json
python -m unittest discover -s tests -v
```

After an editable install, use `certa` in place of `python -m certa.cli`. Commands return 0 for successful operations, 1 for a solve or verification without a verified outcome, and 2 for input or usage errors. For local Netlib MPS files, pass `--suite netlib --problem path/to/instance.mps`. For figure exports, install the optional `plot` extra and pass `--plot benchmark.png`. The repository bundles a transport LP in [JSON](examples/transport.json) and [MPS](examples/transport.mps).

## LP inputs

JSON accepts a dense two-dimensional `A` or sparse zero-based `entries` triplets, plus vectors `b` and `c`. Optional keys include `senses` (one of `=`, `<=`, or `>=` per row), `bounds` (one pair per variable, with `null` for an open endpoint), `direction` (`min` or `max`), and `offset`. Defaults are equality constraints, nonnegative variables, and minimization. The MPS parser supports continuous whitespace-delimited models, including ranged rows and the common continuous bound types. Integer models are rejected.

## Research notes and results

- [Algorithm design and correctness](docs/algorithms.md)
- [Algorithms used by the system](docs/algorithms-used.md)
- [Experimental methodology and limitations](docs/evaluation.md)
- [Measured benchmark summary](examples/benchmark-results.md) and [raw CSV](examples/benchmark-results.csv) and [benchmark plot](examples/benchmark-results.png)
- [Development plan](DEVELOPMENT_PLAN.md) and [implementation status](IMPLEMENTATION_STATUS.md)

