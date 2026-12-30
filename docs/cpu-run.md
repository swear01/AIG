# CPU run reference

Input is one or more existing combinational AIGER files (binary .aig or
ASCII .aag), not a function to synthesize. All must compute the same
function in the same input and output order. The first is the reference.
No latches. The reader has a 1,000,000-node limit. Each input is a
regular file of at most min(32 MiB, requested memory / 16).
With up to 20 inputs verification covers every assignment. For wider
inputs only whole-graph passes other than fraig are available; a separate
ABC executable is needed to prove new outputs.

    aig run 'balance; rewrite -z' in.aig --out a
    aig run flow.cpp in.aig more.aag --epochs 2 --out b
    aig run search in.aig --threads 1 --seed 1 --out c

Each invocation has a fresh destination. A command string applies in order
to each input and keeps its final graph. Separate tokens by whitespace,
steps by semicolons; no empty steps, duplicate flags or nested quoting.
Commands and flags are case-sensitive. See aig run --help NAME for CPU
flags (defaults in parentheses). Depth means the longest AND path.
Individual passes need not improve area or depth. For restructure,
none is a value of --goal only; --max-depth takes an integer.

## Invocation options

* --out DIR (front): creates the directory if needed; cannot reuse a
  directory containing .aig, .aag, .json or unproven, or locked by another run.
* --cpu or --gpu: require that device, no fallback. Without a flag the
  CPU build selects CPU. Search and gate edits are CPU only.
* --seconds S or --wall S (60): execution wall time in seconds.
  --cpu-seconds S (unset): additional CPU time limit; first limit wins.
  Both take positive numbers up to 86400. Search includes supervisor
  CPU; other flows limit the worker. Setup, compilation and final output
  can add elapsed time. A timed search without --epochs ends normally
  when its budget expires; other timeouts are errors.
* --memory-mib M (4096): integer 1..16777216. Available memory, including
  cgroup limits, may impose a smaller budget. The estimator reserves
  headroom and rejects insufficient memory rather than reducing threads.
  At 20 inputs a full truth table needs 128 KiB per node.
* --seed N (1): unsigned 64-bit seed. --epochs N (unset): 1..4294967295
  complete rounds. Command strings start each round from the inputs.
  A C++ flow marks each round explicitly. Only completed rounds count.
* --no-sandbox disables internal Landlock file and seccomp network
  restrictions (otherwise required). Process group restrictions remain.
  This option is for externally isolated environments only. The internal
  restrictions do not provide complete isolation for untrusted code.

## C++20 flows

A .cpp filename selects a single source file (at most 16 MiB). The tool
supplies the header; it compiles with g++ from /usr/bin:/bin, C++20,
-O2 -shared -fPIC, separately limited to 30 wall seconds, 20 CPU seconds
and at most 1024 MiB. Additional local files are not copied.

    #include <aig/flow.hpp>
    AIG_FLOW(example) {
      auto w = flow.worker(flow.seed);
      for (auto c : flow.starts()) flow.keep(w.run(c, "balance"));
    }

AIG_FLOW(name) defines one entry function with argument aig::Flow& flow.
Use a unique function name other than f (reserved by the entry macro).
Errors throw exceptions; uncaught exceptions fail the flow. Public types
below are in namespace aig. The underlying C ABI and handles are internal.

* Flow: uint64_t seed and unsigned epochs (0 without --epochs).
  starts() returns a vector of Circuit copies. worker(uint64_t seed)
  returns a Worker with its own state. running() returns bool indicating
  remaining worker time and epochs, not a guarantee of delivery.
  keep(const Circuit&) sends a candidate for verification against the
  reference. At least one keep is required. epoch() commits the pending
  candidates and increments the round count; valid only with --epochs.
  Exactly that many calls are required in this mode. Both return void.
* Circuit: copyable immutable graph. ands() and depth() return int counts.
* Builder(unsigned n): n inputs. Literals are unsigned: 0 false, 1 true,
  invert by XOR with 1. input(unsigned i) returns 2*(i+1) for 0 <= i < n.
  gate(unsigned x, unsigned y) appends an AND of existing literals and
  returns its literal. Fields: unsigned inputs, vector<unsigned> a and b
  (parallel lists of fanins) and outputs (output literals in order).
  build() returns a Circuit; it does not call keep. Example for two inputs:
  Builder b(2); b.outputs.push_back(b.gate(b.input(0),b.input(1)));
  auto c = b.build();
* Worker(uint64_t seed): movable, not copyable. run(const Circuit&, cmd)
  returns a new Circuit; it does not replace the gate-edit workspace.
  commands::Literal accepts a string literal (names and arity checked
  at compile time) or std::string (checked at runtime). No embedded NUL,
  at most 4096 bytes. text(const char* fmt, ...) returns a printf-formatted
  std::string, e.g. aig::text("resub -K %d", k).
* Worker gate edits: load(const Circuit&) replaces the workspace (void);
  save() returns its current Circuit without sending it. The initial workspace is the first input.
  shrink(int depth, int slack=0) attempts one area move with a depth
  target and up to slack additional gates; true means a replacement,
  not necessarily a size decrease. deepen(int goal, double exchange=1)
  attempts one move toward a smaller depth; true means depth <= goal.
  exchange is a finite positive cost in gates per late gate. A false
  return need not undo changes. shake(int moves) perturbs the graph
  without size or depth bounds (void). Depths, slack and moves are nonnegative.

## Search

Search maintains a size/depth front and exchanges candidates between
workers. --threads N (1, integer 1..1024) requests workers; --epoch-ms N
(500, positive up to 1e8) estimates work per exchange, not a timeout.
--max-depth N (64, integer 1..1000000) bounds the depth targets considered
by the depth scheduler, not the depths of outputs. If the entire front
is deeper, the scheduler can target one level below the shallowest graph.
Both new and original graphs deeper than N can appear in results. --epochs counts exchanges. --set KEY=VALUE
is repeatable, applied in order. See aig run search --settings for names,
defaults, meanings and accepted numeric ranges. The parser accepts real
numbers, even fractional counts and values above 1 for probability
parameters when within the printed ranges. A probability of 1 represents
certainty, not 1 percent. Settings are validated after each assignment. A fixed seed
alone does not fix how many exchanges fit in a time budget.
With --epochs only completed exchanges publish results. Otherwise verified
improvements are sent immediately, even when epochs_done=0. The supervisor
rechecks complete candidates received before the deadline. If no improvement
was retained, settings.improved is false and stderr says so. The thread
count excludes the supervisor, which can use substantial additional CPU
when exchanges are very frequent, including on zero-gate graphs.

## Results and errors

Exit 0 means success; stdout gives the path to summary.json. Exit 1
means an error; stderr gives a diagnostic. Help/listing exits 0 without
processing inputs. Invalid syntax or destination can fail before a
summary exists. A later error, e.g. failed compilation, child signal,
incomplete epochs or timeout, can still leave verified results. Only
candidates received in time count. Abrupt termination of the supervisor
or an output write failure may leave no summary.

The output includes starting graphs in the comparison. A graph dominated
in depth and AND count is omitted. There is at most one binary dD.aig
per retained depth D. summary.json fields:

* version: tool version; status: ok or error; error: diagnostic or empty;
  seed: initial seed; inputs: paths. cpu_seconds includes parent and
  child CPU including compilation and verification; wall_seconds is elapsed.
* requested: auto/cpu/gpu; device and reason: selection and explanation.
  steps: command, implementation, threads and settings (flags or search
  parameters). Dynamic C++ is one step. CPU resub and wide-graph restructure
  can use up to four threads subject to available CPUs; threads records
  peak team size.
* settings: seconds, cpu_seconds (0 if unset), memory_mib, sandbox and
  epochs are limits/options. effective_bytes is the reduced memory budget;
  cgroup_memory indicates reliance on cgroup enforcement instead of a
  worker address-space limit. worker_cpu_seconds measures execution;
  epochs_done counts committed rounds, received counts accepted messages
  for candidates, not front size. Some fields are absent on early failure.
  Optional gpu_service_cpu_seconds, proof_seconds and proof_verified
  describe GPU service CPU, proof time and number proved.
* results: relative file, depth, ands and verified flag. unproven lists
  unproved wide graphs separately under unproven/ with a reason such as
  abc_missing, timeout, undecided or abc_failed.
