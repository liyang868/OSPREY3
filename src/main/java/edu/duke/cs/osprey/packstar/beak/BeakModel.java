/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import edu.duke.cs.osprey.confspace.SimpleConfSpace;
import edu.duke.cs.osprey.ematrix.EnergyMatrix;
import edu.duke.cs.osprey.kstar.pfunc.BoltzmannCalculator;
import java.io.*;
import java.security.*;
import java.util.*;

/** Ordered state projections. Allele zero is the wild type at each position. */
final class BeakModel {
    static final double RT = BoltzmannCalculator.RClassic * BoltzmannCalculator.TClassic;
    final String[] names;
    final String[][] alphabet;
    final State[] states;
    final List<Map<String,Object>> excludedLabels = new ArrayList<>();
    private static final List<String> ORDER = List.of(
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIE", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "SER", "THR", "TRP", "TYR", "VAL", "PRO");

    BeakModel(String[] names, String[][] alphabet, State[] states) {
        this.names = names;
        this.alphabet = alphabet;
        this.states = states;
    }

    BeakModel(SimpleConfSpace[] spaces, EnergyMatrix[] matrices) {
        SimpleConfSpace complex = spaces[0];
        names = complex.positions.stream().map(p -> p.resNum).toArray(String[]::new);
        alphabet = new String[names.length][];
        var order = Comparator.comparingInt((String a) -> ORDER.contains(a) ? ORDER.indexOf(a) : ORDER.size())
                              .thenComparing(Comparator.naturalOrder());
        for (var p : complex.positions) {
            var types = new ArrayList<>(p.resConfs.stream()
                .map(rc -> rc.template.name.toUpperCase(Locale.ROOT)).distinct().sorted(order).toList());
            int wt = types.indexOf(p.resFlex.wildType.toUpperCase(Locale.ROOT));
            if (wt < 0) throw new IllegalArgumentException("Wild type missing at " + p.resNum);
            Collections.rotate(types, -wt);
            alphabet[p.index] = types.toArray(String[]::new);
        }
        states = new State[3];
        BitSet unbound = new BitSet();
        for (int s = 0; s < states.length; s++) {
            int[] global = new int[spaces[s].positions.size()];
            int[][][] domains = new int[global.length][][];
            for (var p : spaces[s].positions) {
                int i = complex.getPositionOrThrow(p.resNum).index;
                if (s > 0 && unbound.get(i)) throw new IllegalArgumentException("Overlapping unbound position " + p.resNum);
                if (s > 0) unbound.set(i);
                global[p.index] = i;
                domains[p.index] = new int[alphabet[i].length][];
                for (int a = 0; a < alphabet[i].length; a++) {
                    String type = alphabet[i][a];
                    int[] rows = p.resConfs.stream().filter(rc -> rc.template.name.equalsIgnoreCase(type))
                        .mapToInt(rc -> rc.index).toArray();
                    if (rows.length == 0) throw new IllegalArgumentException("Missing " + type + " RCs at " + p.resNum);
                    domains[p.index][a] = rows;
                }
                if (Arrays.stream(domains[p.index]).mapToInt(rows -> rows.length).sum() != p.resConfs.size()) {
                    throw new IllegalArgumentException("State alphabets differ at " + p.resNum);
                }
            }
            states[s] = new State(matrices[s], global, domains);
        }
        if (unbound.cardinality() != names.length) throw new IllegalArgumentException("Unbound states must cover the complex");
    }

    static final class Key {
        final int[] values;
        private final int hash;
        Key(int[] values) { this.values = values.clone(); hash = Arrays.hashCode(values); }
        @Override public int hashCode() { return hash; }
        @Override public boolean equals(Object other) { return other instanceof Key k && Arrays.equals(values, k.values); }
    }

    /** Exact zero-support proof: every RC of an identity has +infinite unary
     * energy in at least one state. Keep all RCs of every retained identity,
     * including its individually impossible RCs. Never use energy thresholds. */
    void excludeZeroSupportLabels() {
        for (int i = 0; i < names.length; i++) {
            List<Integer> keep = new ArrayList<>();
            for (int a = 0; a < alphabet[i].length; a++) {
                List<Map<String,Object>> proof = new ArrayList<>();
                for (int s = 0; s < states.length; s++) {
                    var state = states[s];
                    for (int p = 0; p < state.global.length; p++) if (state.global[p] == i) {
                        boolean impossible = true;
                        for (int rc : state.domains[p][a]) {
                            double energy = state.matrix.getOneBody(p,rc);
                            if (Double.isNaN(energy) || energy == Double.NEGATIVE_INFINITY)
                                throw new IllegalArgumentException("Invalid unary energy at " + names[i]);
                            if (energy != Double.POSITIVE_INFINITY) impossible = false;
                        }
                        if (impossible) proof.add(Map.of("state",s,"rc_ids",state.domains[p][a].clone()));
                    }
                }
                if (proof.isEmpty()) keep.add(a);
                else {
                    if (a == 0) throw new IllegalArgumentException("Wild type has zero support at " + names[i]);
                    excludedLabels.add(Map.of("position",names[i],"amino_acid",alphabet[i][a],
                        "reason","all RC unary energies are positive infinity in a required state", "proof",proof));
                }
            }
            String[] old = alphabet[i];
            alphabet[i] = keep.stream().map(a -> old[a]).toArray(String[]::new);
            for (var state : states) for (int p = 0; p < state.global.length; p++) if (state.global[p] == i) {
                int[][] previous = state.domains[p];
                state.domains[p] = keep.stream().map(a -> previous[a]).toArray(int[][]::new);
            }
        }
    }

    List<Map<String,Object>> domainReport() {
        List<Map<String,Object>> report = new ArrayList<>();
        for (int s = 0; s < states.length; s++) {
            var state = states[s];
            for (int p = 0; p < state.global.length; p++) {
                int i = state.global[p];
                var counts = new LinkedHashMap<String,Integer>();
                for (int a = 0; a < alphabet[i].length; a++) counts.put(alphabet[i][a],state.domains[p][a].length);
                report.add(Map.of("state",s,"position",names[i],"rc_counts",counts,
                    "matrix_rc_count",state.matrix.getNumConfAtPos(p)));
            }
        }
        return report;
    }

    static final class State {
        final EnergyMatrix matrix;
        final int[] global;
        final int[][][] domains;
        State(EnergyMatrix matrix, int[] global, int[][][] domains) {
            this.matrix = matrix;
            this.global = global;
            this.domains = domains;
            if (matrix.hasHigherOrderTerms() || matrix.hasHigherOrderTuples()
                    || matrix.getNumPos() != global.length || !Double.isFinite(matrix.getConstTerm())) {
                throw new IllegalArgumentException("BEAK* requires pairwise Em and a finite constant");
            }
        }

        int[][] rows(int[] seq) {
            int[][] rows = new int[global.length][];
            for (int p = 0; p < rows.length; p++) rows[p] = domains[p][seq[global[p]]];
            return rows;
        }

        Key key(int[] seq) {
            int[] values = new int[global.length];
            for (int p = 0; p < values.length; p++) values[p] = seq[global[p]];
            return new Key(values);
        }

        private static void energy(DataOutput out, double value) throws IOException {
            if (Double.isNaN(value) || value == Double.NEGATIVE_INFINITY)
                throw new IllegalArgumentException("Invalid Em entry");
            out.writeDouble(value);
        }

        void fingerprint(DataOutput out) throws IOException {
            out.writeDouble(matrix.getConstTerm());
            out.writeInt(global.length);
            for (int p = 0; p < global.length; p++) {
                out.writeInt(global[p]);
                for (int[] rows : domains[p]) {
                    out.writeInt(rows.length);
                    for (int r : rows) out.writeInt(r);
                }
                for (int a = 0; a < matrix.getNumConfAtPos(p); a++) {
                    energy(out, matrix.getOneBody(p, a));
                    for (int q = 0; q < p; q++) for (int b = 0; b < matrix.getNumConfAtPos(q); b++)
                        energy(out, matrix.getPairwise(p, a, q, b));
                }
            }
        }
    }

    // Exclude the query and time budgets so a stopped run can be extended.
    byte[] contract(int seed, long blockTerms, boolean gpu) throws IOException {
        return contract(seed, blockTerms, gpu, BeakPrecision.configured());
    }

    byte[] contract(int seed, long blockTerms, boolean gpu, BeakPrecision precision) throws IOException {
        MessageDigest sha;
        try { sha = MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException e) { throw new AssertionError(e); }
        try (var out = new DataOutputStream(new BufferedOutputStream(
                new DigestOutputStream(OutputStream.nullOutputStream(), sha)))) {
            out.writeUTF(BeakPolicy.VERSION);
            out.writeUTF(precision.name());
            out.writeDouble(RT);
            out.writeInt(seed);
            out.writeLong(blockTerms);
            out.writeBoolean(gpu);
            out.writeInt(names.length);
            for (int i = 0; i < names.length; i++) {
                out.writeUTF(names[i]);
                out.writeInt(alphabet[i].length);
                for (String type : alphabet[i]) out.writeUTF(type);
            }
            for (State state : states) state.fingerprint(out);
        }
        return sha.digest();
    }
}
