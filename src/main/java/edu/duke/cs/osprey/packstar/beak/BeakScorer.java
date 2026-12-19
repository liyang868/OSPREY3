/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import edu.duke.cs.osprey.gpu.cuda.Gpu;
import java.io.IOException;
import java.math.BigInteger;
import java.util.*;
import java.util.concurrent.*;
import static java.math.BigInteger.*;
import static edu.duke.cs.osprey.packstar.beak.BeakJournal.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;
import static edu.duke.cs.osprey.packstar.beak.BeakRuntime.Request;

/** Plan before touching device memory. The caller alone commits blocks.
 * A device that finishes early takes the next batch, including blocks of
 * the same large state. State identities are local to each projection. */
final class BeakScorer implements AutoCloseable {
    private record Job(Id id, Key key, BeakPlan.Layout layout, Reduction sum) {}
    private record Block(Job job, BigInteger index, long work) {}
    private record Done(BeakRuntime worker, List<Part> parts) {}

    private final BeakPrecision precision;
    private final BeakModel model;
    private final BeakRuntime planner;
    private final List<BeakRuntime> workers = new ArrayList<>();
    private final ExecutorService pool;
    private final BeakJournal journal;
    private final long blockTerms;
    private final double seconds, rate;
    private final long start = System.nanoTime();
    final Map<String,Object> capacity = new LinkedHashMap<>();

    BeakScorer(BeakModel model, BeakJournal journal, List<Gpu> devices, long blockTerms,
               double seconds, double rate) {
        this(model,journal,devices,blockTerms,seconds,rate,BeakPrecision.configured());
    }

    BeakScorer(BeakModel model, BeakJournal journal, List<Gpu> devices, long blockTerms,
               double seconds, double rate, BeakPrecision precision) {
        if (journal != null && journal.precision != precision) throw new IllegalArgumentException("Journal precision mismatch");
        this.precision = precision;
        this.model = model;
        this.journal = journal;
        this.blockTerms = blockTerms;
        this.seconds = seconds;
        this.rate = rate;
        planner = new BeakRuntime(model, null, precision);
        if (devices.isEmpty()) workers.add(new BeakRuntime(model, null, precision));
        else for (Gpu device : devices) workers.add(new BeakRuntime(model, device, precision));
        pool = Executors.newFixedThreadPool(workers.size());
    }

    private Id id(int state, Key key) {
        return new Id(state, model.states[state].key(key.values));
    }

    private double remaining() { return seconds - (System.nanoTime() - start) / 1e9; }

    // Return a stop reason or null when all requested states are complete.
    String score(List<Key> keys, boolean planOnly) throws IOException {
        Map<Id,Job> jobs = new LinkedHashMap<>();
        BigInteger terms = ZERO, left = ZERO, blocks = ZERO;
        BigInteger largest = ZERO;
        int wide = 0;
        for (Key key : keys) for (int s = 0; s < model.states.length; s++) {
            Id id = id(s, key);
            if (jobs.containsKey(id)) continue;
            var layout = planner.new Task(new Request(s, key.values, ZERO, blockTerms)).layout;
            Reduction sum = planOnly ? new Reduction(precision) : journal.get(id);
            BigInteger missing = layout.volume().subtract(sum.covered);
            if (missing.signum() < 0 || sum.next.compareTo(layout.blocks()) > 0
                    || (missing.signum() == 0) != sum.next.equals(layout.blocks()))
                throw new IOException("Inconsistent checkpoint coverage");
            terms = terms.add(layout.volume());
            largest = largest.max(layout.volume());
            if (layout.volume().bitLength() > 63) wide++;
            left = left.add(missing);
            blocks = blocks.add(layout.blocks());
            jobs.put(id, new Job(id,key,layout,sum));
        }
        double estimated = left.doubleValue() / rate / workers.size();
        capacity.put("sequences", keys.size());
        capacity.put("distinct_states", jobs.size());
        capacity.put("cartesian_terms", terms);
        capacity.put("largest_state", largest);
        capacity.put("states_above_long", wide);
        capacity.put("blocks", blocks);
        capacity.put("remaining_terms", left);
        capacity.put("terms_per_worker_second", rate);
        capacity.put("estimated_seconds", estimated);
        capacity.put("plan_hits", planner.plans.hits);
        if (planOnly) return "plan_only";
        if (left.signum() == 0) return null;
        if (remaining() <= 0) return "time_budget";
        if (estimated > remaining()) return "estimated_timeout";
        return dispatch(jobs.values());
    }

    private final class Cursor {
        private final Iterator<Job> jobs;
        private Job job;
        private BigInteger index;
        Cursor(Collection<Job> jobs) { this.jobs = jobs.iterator(); }

        List<Block> batch() {
            List<Block> batch = new ArrayList<>();
            long terms = 0;
            while (batch.size() < 32) {
                if (job == null || index.equals(job.layout.blocks())) {
                    if (!jobs.hasNext()) break;
                    job = jobs.next();
                    index = job.sum.next;
                    continue;
                }
                if (!job.sum.saved(index)) {
                    long work = job.layout.tile(index).work();
                    if (!batch.isEmpty() && work > blockTerms - terms) break;
                    batch.add(new Block(job,index,work));
                    terms += work;
                }
                index = index.add(ONE);
            }
            return batch;
        }
    }

    private Done execute(BeakRuntime worker, List<Block> batch) throws Exception {
        List<Request> requests = batch.stream().map(b ->
            new Request(b.job.id.state(), b.job.key.values, b.index, blockTerms)).toList();
        double[] values = worker.execute(requests);
        List<Part> parts = new ArrayList<>();
        for (int i = 0; i < values.length; i++) {
            var b = batch.get(i);
            parts.add(new Part(b.job.id, b.index, b.work, values[i]));
        }
        return new Done(worker, parts);
    }

    private String dispatch(Collection<Job> jobs) throws IOException {
        Cursor cursor = new Cursor(jobs);
        var queue = new ExecutorCompletionService<Done>(pool);
        var idle = new ArrayDeque<>(workers);
        int inFlight = 0;
        boolean exhausted = false;
        try {
            while (true) {
                while (!idle.isEmpty() && !exhausted && remaining() > 0) {
                    var batch = cursor.batch();
                    if (batch.isEmpty()) { exhausted = true; break; }
                    var worker = idle.remove();
                    queue.submit(() -> execute(worker, batch));
                    inFlight++;
                }
                if (inFlight == 0) break;
                Done result = queue.take().get();
                inFlight--;
                journal.commit(result.parts);
                idle.add(result.worker);
            }
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted BEAK* scoring", ex);
        } catch (ExecutionException ex) {
            throw new IOException("BEAK* worker failed", ex.getCause());
        }
        for (Job job : jobs) {
            if (!job.sum.next.equals(job.layout.blocks())) return "time_budget";
            if (!job.sum.covered.equals(job.layout.volume())) throw new IOException("Incomplete state coverage");
        }
        return null;
    }

    double[] values(Key key) {
        double[] z = new double[3];
        for (int s = 0; s < z.length; s++) z[s] = journal.get(id(s,key)).value;
        return z;
    }

    List<Map<String,Object>> report() { return workers.stream().map(BeakRuntime::report).toList(); }

    @Override public void close() {
        pool.shutdownNow();
        boolean interrupted = false;
        while (!pool.isTerminated()) {
            try { pool.awaitTermination(1, TimeUnit.SECONDS); }
            catch (InterruptedException ex) { interrupted = true; }
        }
        for (var worker : workers) worker.close();
        if (interrupted) Thread.currentThread().interrupt();
    }
}
