/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.math.BigInteger;
import java.util.*;
import java.util.stream.IntStream;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;

/** WT-anchored F2, edgeAll menu and one EI observation per round. */
final class BeakPolicy {
    private static final int MENU = 60, LOCAL = 48;
    private final int seed;
    private final int[] sizes, axes;
    private final BigInteger volume;
    private final Set<Key> visited = new HashSet<>();
    private final List<Leader> leaders = new ArrayList<>();
    private final int[] offsets;
    private final double[] single;
    private final double[][] pair;
    private final K3Posterior gp;
    private double base;
    private record Leader(Key key, double score) {}

    BeakPolicy(int[] sizes, int seed) {
        this.seed = seed;
        this.sizes = sizes.clone();
        axes = IntStream.range(0, sizes.length).filter(i -> sizes[i] > 1).toArray();
        BigInteger count = BigInteger.ONE;
        offsets = new int[sizes.length];
        int labels = 0;
        for (int i = 0; i < sizes.length; i++) {
            offsets[i] = labels - 1;
            labels = Math.addExact(labels, sizes[i] - 1);
            count = count.multiply(BigInteger.valueOf(sizes[i]));
        }
        single = new double[labels];
        pair = new double[labels][];
        for (int i : axes) for (int a = 1; a < sizes[i]; a++)
            pair[offsets[i]+a] = new double[offsets[i]+1];
        volume = count;
        gp = new K3Posterior(sizes);
    }

    List<Key> initial() {
        List<Key> keys = new ArrayList<>();
        int[] x = new int[sizes.length];
        keys.add(new Key(x));
        for (int i : axes) {
            for (int a = 1; a < sizes[i]; a++) {
                x[i] = a;
                keys.add(new Key(x));
            }
            x[i] = 0;
        }
        for (int i : axes) for (int j : axes) if (i < j) {
            for (int a = 1; a < sizes[i]; a++) for (int b = 1; b < sizes[j]; b++) {
                x[i] = a;
                x[j] = b;
                keys.add(new Key(x));
            }
            x[i] = x[j] = 0;
        }
        return keys;
    }

    // Each nonreference label has a compact index. Store only contrasts
    // with earlier sites and avoid allocating a sequence per lookup.
    double f2(Key key) {
        double first = 0, second = 0;
        int[] x = key.values;
        for (int i : axes) if (x[i] != 0) {
            int a = offsets[i] + x[i];
            first += single[a];
            for (int j : axes) if (i < j && x[j] != 0) second += pair[offsets[j]+x[j]][a];
        }
        return base + first + second;
    }

    void observe(Key key, double score, boolean warm) {
        if (!Double.isFinite(score) || !visited.add(key))
            throw new IllegalArgumentException("BEAK* requires distinct finite observations");
        if (warm) {
            int a = -1, b = -1;
            for (int i : axes) if (key.values[i] != 0) {
                if (a < 0) a = offsets[i] + key.values[i];
                else b = offsets[i] + key.values[i];
            }
            if (a < 0) base = score;
            else if (b < 0) single[a] = score - base;
            else pair[b][a] = score - base - single[a] - single[b];
        } else {
            gp.append(key.values, score - f2(key));
        }
        int at = 0;
        while (at < leaders.size() && leaders.get(at).score >= score) at++;
        if (at < 5) {
            leaders.add(at, new Leader(key, score));
            if (leaders.size() > 5) leaders.remove(5);
        }
    }

    private void offer(Set<Key> out, int[] x) {
        Key key = new Key(x);
        if (!visited.contains(key)) out.add(key);
    }

    private int[] decode(long code) {
        int[] x = new int[sizes.length];
        for (int i : axes) {
            x[i] = (int)(code % sizes[i]);
            code /= sizes[i];
        }
        return x;
    }

    List<Key> menu() {
        int n = volume.subtract(BigInteger.valueOf(visited.size())).min(BigInteger.valueOf(MENU)).intValueExact();
        if (n == 0) return List.of();
        Set<Key> out = new LinkedHashSet<>();
        local:
        for (var leader : leaders) {
            int[] x = leader.key.values.clone();
            for (int i : axes) {
                for (int step = 1; step < sizes[i]; step++) {
                    x[i] = (leader.key.values[i] + step) % sizes[i];
                    offer(out, x);
                    if (out.size() == Math.min(n, LOCAL)) break local;
                }
                x[i] = leader.key.values[i];
            }
        }

        var rng = new MenuRandom(seed, gp.size(), 969);
        int[] x = new int[sizes.length];
        if (Arrays.stream(axes).allMatch(i -> sizes[i] == 2)) {
            int[] order = axes.clone();
            rng.shuffle(order);
            for (int i : axes) x[i] = 1;
            if (out.size() < n) offer(out, x);
            for (int i : order) {
                if (out.size() == n) break;
                x[i] = 0;
                offer(out, x);
                x[i] = 1;
            }
        } else {
            int trials = 2 * (n - out.size());
            for (int t = 0; t < trials && out.size() < n; t++) {
                for (int i : axes) x[i] = 1 + (int)rng.below(sizes[i] - 1);
                offer(out, x);
            }
        }

        rng = new MenuRandom(seed, gp.size(), 93);
        for (int draws = 0; out.size() < n; draws++) {
            if (volume.bitLength() > 63) {
                for (int i : axes) x[i] = (int)rng.below(sizes[i]);
                offer(out, x);
            } else if (draws < 4096) {
                offer(out, decode(rng.below(volume.longValueExact())));
            } else {
                // Avoid unbounded rejection sampling near exhaustion.
                for (long i = 0; out.size() < n; i++) offer(out, decode(i));
            }
        }
        return List.copyOf(out);
    }

    Key choose(List<Key> menu) {
        double[] means = menu.stream().mapToDouble(this::f2).toArray();
        int[][] inputs = menu.stream().map(k -> k.values).toArray(int[][]::new);
        return menu.get(gp.choose(inputs, means, leaders.get(0).score));
    }
    int rechecks() { return gp.rechecks; }
}
