/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.util.Arrays;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.*;

/** Six synchronous damped sum-product sweeps. This is a prior, never an Em
 * observation. State constants cancel in the WT-anchored contrast. */
final class BethePrior {
    private final Graph[] graphs;

    BethePrior(BeakModel model) {
        graphs = Arrays.stream(model.states).map(Graph::new).toArray(Graph[]::new);
    }

    float value(Key key) {
        float result = graphs[0].estimate(key) - graphs[1].estimate(key) - graphs[2].estimate(key);
        if (!Float.isFinite(result)) throw new ArithmeticException("Nonfinite Bethe approximation");
        return result;
    }

    private static float exp(float x) { return (float)Math.exp(x); }
    private static float log(float x) { return (float)Math.log(x); }

    private static float logSum(float[] values, int length) {
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < length; i++) max = Math.max(max, values[i]);
        if (!Float.isFinite(max)) return max;
        float sum = 0;
        for (int i = 0; i < length; i++) sum += exp(values[i] - max);
        return max + log(sum);
    }

    // Cache a scaled block for each directed identity pair. Keep log weights
    // for the fallback when all significant products would underflow.
    private static final class Block {
        final float[] weights, logs;
        final float shift;

        Block(State st, int i, int j, int a, int b) {
            int[] src = st.domains[i][a], dest = st.domains[j][b];
            weights = new float[Math.multiplyExact(src.length, dest.length)];
            logs = new float[weights.length];
            float max = Float.NEGATIVE_INFINITY;
            int k = 0;
            for (int r : dest) for (int s : src) {
                float v = (float)BeakPrecision.FP32.weight(st.matrix.getPairwise(j,r,i,s));
                max = Math.max(max, v);
                logs[k++] = v;
            }
            if (!Float.isFinite(max)) throw new ArithmeticException("No finite pair support");
            shift = max;
            for (k = 0; k < logs.length; k++) weights[k] = exp(logs[k] - shift);
        }
    }

    // Graph owns reusable scratch. Coordinates are local to each state.
    private static final class Graph {
        final State st;
        final int n;
        final float[][][] unary;
        final Block[][][] blocks;
        final int[] labels, counts;
        final float[][] fields;
        final float[] cavity, mass, terms;
        float[][] messages, next;

        Graph(State st) {
            this.st = st;
            n = st.global.length;
            labels = new int[n];
            counts = new int[n];
            unary = new float[n][][];
            blocks = new Block[n*n][][];
            int width = 0;
            for (int i = 0; i < n; i++) {
                unary[i] = new float[st.domains[i].length][];
                for (int a = 0; a < unary[i].length; a++) {
                    int[] rc = st.domains[i][a];
                    width = Math.max(width, rc.length);
                    unary[i][a] = new float[rc.length];
                    for (int r = 0; r < rc.length; r++)
                        unary[i][a][r] = (float)BeakPrecision.FP32.weight(st.matrix.getOneBody(i,rc[r]));
                }
                for (int j = 0; j < n; j++) if (i != j)
                    blocks[i*n+j] = new Block[unary[i].length][st.domains[j].length];
            }
            fields = new float[n][width];
            messages = new float[n*n][width];
            next = new float[n*n][width];
            cavity = new float[width];
            mass = new float[width];
            terms = new float[width];
        }

        float estimate(Key key) {
            for (int i = 0; i < n; i++) {
                labels[i] = key.values[st.global[i]];
                counts[i] = unary[i][labels[i]].length;
            }
            for (float[] row : messages) Arrays.fill(row, 0);
            for (int t = 0; ; t++) {
                float sum = 0;
                for (int i = 0; i < n; i++) {
                    float[] field = fields[i];
                    System.arraycopy(unary[i][labels[i]], 0, field, 0, counts[i]);
                    for (int j = 0; j < n; j++) if (j != i) {
                        float[] incoming = messages[j*n+i];
                        for (int a = 0; a < counts[i]; a++) field[a] += incoming[a];
                    }
                    float z = logSum(field, counts[i]);
                    sum += z;
                    for (int a = 0; a < counts[i]; a++) field[a] -= z;
                }
                boolean finalPass = t == 6;
                for (int i = 0; i < n; i++) for (int j = finalPass ? i+1 : 0; j < n; j++) {
                    if (i != j) sum += update(i, j, finalPass);
                }
                if (finalPass) return sum;
                float[][] swap = messages;
                messages = next;
                next = swap;
            }
        }

        private float update(int i, int j, boolean finalPass) {
            Block[][] edge = blocks[i*n+j];
            Block block = edge[labels[i]][labels[j]];
            if (block == null) {
                block = new Block(st, i, j, labels[i], labels[j]);
                edge[labels[i]][labels[j]] = block;
            }
            int from = counts[i], to = counts[j];
            float max = Float.NEGATIVE_INFINITY;
            for (int a = 0; a < from; a++) {
                cavity[a] = fields[i][a] - messages[j*n+i][a];
                max = Math.max(max, cavity[a]);
            }
            for (int a = 0; a < from; a++) mass[a] = exp(cavity[a] - max);
            float[] raw = next[i*n+j], old = messages[i*n+j];
            for (int b = 0; b < to; b++) {
                int start = b*from;
                float v = 0;
                for (int a = 0; a < from; a++) v += mass[a]*block.weights[start+a];
                if (v > 1e-25f) raw[b] = log(v) + max + block.shift;
                else {
                    for (int a = 0; a < from; a++) terms[a] = cavity[a] + block.logs[start+a];
                    raw[b] = logSum(terms, from);
                }
            }
            if (finalPass) {
                for (int b = 0; b < to; b++) terms[b] = fields[j][b] - old[b] + raw[b];
                return logSum(terms, to);
            }
            float top = Float.NEGATIVE_INFINITY;
            for (int b = 0; b < to; b++) top = Math.max(top, raw[b]);
            if (!Float.isFinite(top)) throw new ArithmeticException("No finite Bethe message");
            for (int b = 0; b < to; b++)
                raw[b] = .25f*old[b] + .75f*Math.max(-80f, raw[b]-top);
            return 0;
        }
    }
}
