/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import com.fasterxml.jackson.databind.ObjectMapper;
import edu.duke.cs.osprey.confspace.SimpleConfSpace;
import edu.duke.cs.osprey.ematrix.EnergyMatrix;
import edu.duke.cs.osprey.gpu.cuda.Gpu;
import edu.duke.cs.osprey.gpu.cuda.Gpus;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;

/** BEAK* search over three pairwise Em matrices. The ordinary PACK*
 * estimator and its confidence intervals are independent of this route. */
public final class BeakSearch {
    private final BeakPrecision precision;
    private final Path output, checkpoint;
    private final int seed, queries;
    private final double seconds;
    private final boolean planOnly;

    public BeakSearch(Path directory, String designId) {
        precision = BeakPrecision.configured();
        seed = Integer.parseInt(option("seed", "7"));
        queries = Integer.parseInt(option("queries", "2048"));
        seconds = Double.parseDouble(option("seconds", "600"));
        planOnly = Boolean.parseBoolean(option("planOnly", "false"));
        if (seed < 0 || queries < 0 || !Double.isFinite(seconds) || seconds <= 0)
            throw new IllegalArgumentException("Invalid BEAK* budget or seed");
        String prefix = designId + "_beak_v1_" + precision.name().toLowerCase(Locale.ROOT);
        output = directory.resolve(prefix + (planOnly ? "_plan.json" : ".json"));
        checkpoint = directory.resolve(prefix + ".blocks");
    }

    private static String option(String name, String fallback) {
        return System.getProperty("packstar.beak." + name, fallback);
    }

    public void run(SimpleConfSpace complex, EnergyMatrix complexEm, SimpleConfSpace protein,
                    EnergyMatrix proteinEm, SimpleConfSpace ligand, EnergyMatrix ligandEm) throws IOException {
        run(new BeakModel(new SimpleConfSpace[]{complex, protein, ligand},
            new EnergyMatrix[]{complexEm, proteinEm, ligandEm}));
    }

    private List<Gpu> devices() {
        if (planOnly || !Boolean.parseBoolean(System.getProperty("packstar.dp.gpu", "true"))) return List.of();
        if (BeakSearch.class.getResource("/gpuKernels/cuda/" + precision.module + ".bin") == null) {
            if (System.getProperty("packstar.dp.gpu") != null ||
                    (precision == BeakPrecision.FP32 && BeakSearch.class.getResource("/gpuKernels/cuda/beak.bin") != null))
                throw new IllegalStateException("Run compileCuda_beak before requesting BEAK* GPU scoring");
            System.out.println("BEAK* using CPU. Build compileCuda_beak to enable CUDA.");
            return List.of();
        }
        var visible = Gpus.get().getGpus();
        if (visible.isEmpty() && System.getProperty("packstar.dp.gpu") != null)
            throw new IllegalStateException("BEAK* GPU scoring requested but no CUDA device is available");
        return visible;
    }

    void run(BeakModel model) throws IOException {
        var inputDomains = model.domainReport();
        String infeasible = option("infeasible", "fail");
        if (infeasible.equals("exclude_zero_support")) model.excludeZeroSupportLabels();
        else if (!infeasible.equals("fail")) throw new IllegalArgumentException("Unknown infeasible policy: " + infeasible);
        var devices = devices();
        boolean gpu = !devices.isEmpty();
        boolean gpuPlan = gpu || planOnly && Boolean.parseBoolean(System.getProperty("packstar.dp.gpu", "true"));
        long limit = Long.parseLong(option("blockTerms", gpuPlan ? "1000000000" : "1000000"));
        double rate = Double.parseDouble(option("termsPerSecond", gpuPlan ? "1e9" : "1e6"));
        if (limit <= 0 || !Double.isFinite(rate) || rate <= 0)
            throw new IllegalArgumentException("Invalid BEAK* block size or throughput");
        Files.createDirectories(output.toAbsolutePath().getParent());
        byte[] signature = model.contract(seed, limit, gpuPlan, precision);
        try (var journal = planOnly ? null : new BeakJournal(checkpoint, signature, precision);
             var scorer = new BeakScorer(model, journal, devices, limit, seconds, rate, precision)) {
            var result = new LinkedHashMap<String,Object>();
            long entries = 0;
            for (var state : model.states) {
                long stride = 0;
                for (int p = 0; p < state.global.length; p++) stride += state.matrix.getNumConfAtPos(p);
                entries = Math.addExact(entries, Math.multiplyExact(stride, stride));
            }
            result.put("packed_factor_entries", entries);
            result.put("fits_gpu_factor_limit", entries <= (16L << 20));
            if (gpu && entries > (16L << 20))
                throw new IllegalArgumentException("BEAK* GPU factor limit exceeded. Use CPU scoring.");
            result.put("route", "beak");
            result.put("policy", BeakPolicy.VERSION);
            result.put("policy_precision", "FP32");
            result.put("acquisition", "one_step_ei");
            result.put("infeasible_policy", infeasible);
            result.put("input_domains", inputDomains);
            result.put("search_domains", model.domainReport());
            result.put("excluded_zero_support_labels", model.excludedLabels);
            result.put("requested_search_queries", queries);
            result.put("reference", "wt");
            result.put("precision", precision.name());
            var reference = new LinkedHashMap<String,String>();
            for (int p = 0; p < model.names.length; p++) reference.put(model.names[p], model.alphabet[p][0]);
            result.put("reference_sequence", reference);
            result.put("seed", seed);
            result.put("contract", HexFormat.of().formatHex(signature));
            result.put("block_terms", limit);
            var policy = new BeakPolicy(Arrays.stream(model.alphabet).mapToInt(a -> a.length).toArray(), seed);
            List<Key> initial = policy.initial();
            String stop = scorer.score(initial, planOnly);
            result.put("initial_capacity", new LinkedHashMap<>(scorer.capacity));
            result.put("warm_sequences", stop == null ? initial.size() : 0);
            int paid = 0;
            var best = new Best();
            if (stop == null) {
                for (var key : initial) best.record(policy, key, scorer.values(key), true);
                while (paid < queries) {
                    var menu = policy.menu(model);
                    if (menu.isEmpty()) { stop = "exhausted"; break; }
                    var next = policy.choice();
                    stop = scorer.score(List.of(next), false);
                    if (stop != null) break;
                    best.record(policy, next, scorer.values(next), false);
                    paid++;
                }
                best.write(model, result);
                if (stop == null) stop = "query_budget";
                else if (!stop.equals("exhausted")) result.put("pending_capacity", scorer.capacity);
            }
            result.put("stop", stop);
            result.put("search_queries", paid);
            if (journal != null) {
                result.put("restored_blocks", journal.restored);
                result.put("new_blocks", journal.written);
                result.put("workers", scorer.report());
            }
            publish(result);
            System.out.println("BEAK* " + stop + " (" + paid + " queries), results in " + output);
        }
    }

    private final class Best {
        Key key;
        double[] z;
        double value = Double.NEGATIVE_INFINITY;

        void record(BeakPolicy policy, Key key, double[] z, boolean warm) {
            double score = precision.minus(precision.minus(z[0], z[1]), z[2]);
            if (!Double.isFinite(score)) throw new IllegalArgumentException(
                "BEAK* requires finite three-state scores, found " + Arrays.toString(z)
                + " at " + Arrays.toString(key.values));
            policy.observe(key, score, warm);
            if (score > value) {
                this.key = key;
                this.z = z;
                value = score;
            }
        }

        void write(BeakModel model, Map<String,Object> result) {
            var seq = new LinkedHashMap<String,String>();
            for (int i = 0; i < key.values.length; i++) seq.put(model.names[i], model.alphabet[i][key.values[i]]);
            result.put("sequence", seq);
            result.put("em_log_k", value);
            result.put("em_log_z", Map.of("complex", z[0], "protein", z[1], "ligand", z[2]));
        }
    }

    private void publish(Object result) throws IOException {
        Path pending = Files.createTempFile(output.toAbsolutePath().getParent(), ".beak-", ".tmp");
        try {
            new ObjectMapper().writerWithDefaultPrettyPrinter().writeValue(pending.toFile(), result);
            Files.move(pending, output, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(pending);
        }
    }
}
