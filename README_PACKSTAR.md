# PACK*

Probably Approximately Correct partition-function estimation in OSPREY 3.
PACK* fits a proposal distribution, normalizes and samples it with branch
DP, and corrects samples to a fixed continuously minimized target. K* combines
state intervals into binding-score intervals.

This version includes the default estimator and CPU/CUDA execution. Experimental
preflight workflows, distributed orchestration, alternative fitting policies,
functional-event observables, native SIMD experiments, and timing/audit exporters
are excluded. The original OSPREY algorithms remain available.

## Build

Use JDK 17 and the included Gradle wrapper:

```bash
./gradlew classes writePackStarClasspath
```

The main runtime classpath is written to `build/packstar-classpath.txt`.
Building and running a design does not require compiling tests. To redirect
build output, set `OSPREY_BUILD_ROOT` to a directory you choose; to choose the
classpath file, set `PACKSTAR_CLASSPATH_FILE`.

CPU execution needs no CUDA device. GPU execution requires a CUDA driver and a
GPU compatible with the included kernels. `./gradlew compileCuda` rebuilds the
kernels; `NVCC`, `CUDA_HOME`, and `OSPREY_CUDA_ARCHS` select the compiler and
target architectures.

## Run a design

Supply a prepared PDB and explicit protein/ligand chain selections. Residue IDs
and amino-acid choices below are placeholders for your system:

```bash
java --add-modules jdk.incubator.foreign \
  --add-opens java.base/java.util=ALL-UNNAMED \
  --add-opens java.base/java.lang=ALL-UNNAMED \
  --add-opens java.base/java.lang.invoke=ALL-UNNAMED \
  -Dpackstar.design.pdbPath=input.pdb \
  -Dpackstar.design.proteinChains=A -Dpackstar.design.ligandChains=B \
  '-Dpackstar.design.mutable=A42=ALA,SER' \
  '-Dpackstar.design.flexible=A43;B15' \
  -cp "$(cat build/packstar-classpath.txt)" \
  edu.duke.cs.osprey.packstar.PackStarDesignRunner
```

The default uses two CPU workers and writes results to `packstar-results/`
relative to the working directory. `packstar.design.outputDir` chooses another
directory. No user-specific filesystem location or cluster setup is required.

GPU DP is enabled by default. To run entirely on the CPU, add
`-Dpackstar.dp.gpu=false` before `-cp`. Energy minimization and proposal sampling
use the CPU by default.

To also use one GPU for energy minimization and proposal sampling, add these
JVM options before `-cp`:

```text
-Dpackstar.design.numGpus=1
-Dpackstar.pac.sampling.gpu=true
```

GPU execution retains bounded memory use, child-table slicing, out-of-core
execution, and support for multiple visible GPUs. Small workloads can use the
CPU path when GPU dispatch would add overhead.

To optionally export the final proposal's GMEC for each evaluated complex-state sequence, add
`-Dpackstar.design.outputGmec=true`. This is disabled by default. The runner
writes `<designId>_gmec.csv` and `<designId>_gmec/rank_0001.pdb`, etc., with ranks
matching the ordinary results CSV. The additional output reports rotamer
assignments, proposal energy, and continuously minimized energy.

As in BWM*, a min-sum pass over the existing branch decomposition records
optimal rotamer choices and reconstructs the GMEC by traceback. This GMEC is
the minimum of the final frozen proposal energy (including learned unary/pair
corrections), equivalently the most probable conformation of that proposal.
When adaptation is skipped, it uses the initial proposal. The PDB is obtained by
continuously minimizing that rotamer assignment; it is not a certified GMEC
of the full continuous target. Enabling export adds DP work and one structure
minimization per available sequence. Sequences without a finite frozen proposal are
reported in the sidecar CSV without a PDB. Ordinary partition-function
statistics and the main results CSV schema are unchanged.

For an existing Java conformational space, use `PackStarPartitionFunction`,
call `init(epsilon)`, then `compute(maxSamples)` and `makeResult()`, and close
the partition function after copying its result.
The entry point directly owns the PACK* branch-DP backend and configuration
scope. Results report actual CCD calls and logical sample counts; per-sample
trace callbacks are no longer part of the API. Use this entry point in place of
the removed `PackStarBound` and `getDelegate()` API.
Java callers can call `setGmecEnabled(true)` before `makeResult()` to retain the
proposal GMEC in `PackStarResult.gmec`; the result survives closing the
partition function.

## BEAK* sequence search

Add `-Dpackstar.design.search=beak` to the design command above. The default
command continues to run PACK*. BEAK* uses Java 17 for search and scheduling.
CPU scoring needs no additional build step. To enable the FP64 CUDA path, build
the BEAK* kernel **before** packaging the resources, using the following command on an A5000.

```bash
OSPREY_CUDA_ARCHS=86 ./gradlew compileCuda_beak classes writePackStarClasspath
```

Set the architecture for your device. With the module on the classpath, BEAK*
uses one persistent context per visible CUDA device. Limit visibility with
`CUDA_VISIBLE_DEVICES`. Use `-Dpackstar.dp.gpu=false` for CPU scoring or
`-Dpackstar.dp.gpu=true` to require GPU support. Tiny states can still be
summed on the CPU. Matrix construction has its own `packstar.design.numGpus`
setting.

BEAK* maximizes ln Z(complex) − ln Z(protein) − ln Z(ligand) for the full
pairwise minimizing energy matrices. It reports the best observed Em score.
This score has no PAC interval or guarantee of global optimality. All three
states must support the same identities at corresponding positions, including
the wild type, and evaluated scores must be finite.

Initialization covers WT and every allowed single and double substitution.
The F2 model uses their anchored contrasts. Each subsequent query maximizes
expected improvement on an edgeAll menu of up to 60 unseen sequences. Up to
48 are one edit from the five leading observations. The remaining slots use
high-activity proposals and uniform backfill. The K3 posterior updates its
Cholesky factor after each paid observation. Only mutable positions enter its
normalization. For unequal alphabets the normalizer is the expected number
of triples of nonreference sites under uniform independent draws.

| JVM option | Default | Meaning |
| --- | --- | --- |
| `packstar.beak.planOnly` | false | Report initialization work after constructing the matrices, without scoring. Estimates use one worker. |
| `packstar.beak.queries` | 2048 | Total EI queries after initialization. Use 0 for initialization alone. |
| `packstar.beak.seed` | 7 | Nonnegative seed for round-specific PCG64 streams. |
| `packstar.beak.seconds` | 600 | Per-invocation scoring and search budget in seconds, including initialization. In-flight batches drain at the deadline. |
| `packstar.beak.termsPerSecond` | GPU 1e9, CPU 1e6 | Estimated Cartesian terms per second per worker for admission. Calibrate on your hardware. |
| `packstar.beak.blockTerms` | GPU 1e9, CPU 1e6 | Maximum terms per reduction tile. |

A plan writes `<designId>_beak_plan.json`. The search writes
`<designId>_beak.json` with the stop reason, completed query count, worker
counters and, once initialization is complete, the best sequence and three
log partition functions. Check `device_groups` and kernel launches to confirm
actual GPU execution. An `estimated_timeout` means the remaining estimated
work exceeds the budget. Slicing bounds storage and restart cost, while the
Cartesian product can still be prohibitive. Each device uses at most 1 GiB
of explicit workspace, including up to 2^24 packed factor entries. Each
state permits at most 62 active positions after folding singleton domains.

The single-writer `<designId>_beak.blocks` journal records completed tiles.
Restart with the same output directory, design ID, matrices, reference, seed,
backend and tile limit. The runner reconstructs the matrices and checks a
SHA-256 fingerprint before replaying the selected sequence history. Partial
log Z values are combined in tile order. A state can be shared only when its
entire sequence projection agrees. The time and query budgets may be raised.
Use a different design ID for a separate search.

For synthetic regression tests run
`./gradlew -Dpackstar.dp.gpu=false test --tests 'edu.duke.cs.osprey.packstar.beak.*'`.
After building the kernel, the additional device checks run with
`./gradlew -Dpackstar.test.beakGpu=true test --tests 'edu.duke.cs.osprey.packstar.beak.TestBeakGpu'`.

## Defaults and statistical assumptions

| Setting | Default |
| --- | --- |
| `packstar.pac.confidence` | Failure-probability budget delta = 0.05 |
| `packstar.pac.targetEpsilon` | Interval width target, 1 - lower/upper = 0.683 |
| `packstar.pac.randomSeed` | 42, combined with the state identity |
| `packstar.pac.samples` | 1,000, used to size training and pilot batches |
| `packstar.pac.maxEstSamples` | 4,000 independent final draws |
| `packstar.cutoff.residualBudget` | 0.5 kcal/mol |
| `packstar.dp.gpu` | true |
| `packstar.pac.sampling.gpu` | false |

The proposal learns unary and pair corrections with joint residual fitting.
Adaptation preserves the interaction graph and branch decomposition.
Candidate scale is fixed at one and model selection uses two folds; the former
`packstar.pac.frequencySeverity.alphaGrid` and
`packstar.pac.frequencySeverity.folds` settings are removed.

The interval combines a clipped-weight bound with an exceedance-probability
bound. Its upper endpoint assumes a bound on conditional mean excess; the
default value 20 is an assumption, not an experimentally established constant.
A diagnostic can reject that assumption, but passing does not establish it.
Coverage also requires fixed pre-final choices, proposal support, and independent
final draws. A per-state delta is not a design-wide guarantee.

The residual budget changes the interaction model. Report it with results;
intervals concern that finite conformational space and minimization model,
not experimental binding affinity.

## Tests

```bash
./gradlew test \
  --tests 'edu.duke.cs.osprey.packstar.*' \
  --tests 'edu.duke.cs.osprey.branchdp.*'
```

Tests cover the estimator, real CCD/sample accounting, numerical boundaries,
DP storage, and CPU/GPU agreement. CUDA cases skip when no compatible device is
available. Historical experiment drivers and tests of removed modes are excluded.

See [README.md](README.md), [LICENSE.txt](LICENSE.txt), and
[CITING_OSPREY.txt](CITING_OSPREY.txt) for OSPREY installation, licensing, and
citation information.
