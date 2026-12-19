/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;

/** WT anchored projection. The caller supplies WT, then singles, then doubles. */
final class PairProjection {
    private final int[] offset;
    private final float[] single;
    private final float[][] pair;
    private final float[] terms;
    private float base;

    PairProjection(int[] sizes) {
        offset = new int[sizes.length];
        int n = 0;
        for (int i = 0; i < sizes.length; i++) {
            offset[i] = n;
            n = Math.addExact(n, sizes[i]);
        }
        single = new float[n];
        pair = new float[n][n];
        terms = new float[Math.max(sizes.length, sizes.length*(sizes.length-1)/2)];
    }

    void add(Key key, float value) {
        int a = -1, b = -1;
        for (int i = 0; i < offset.length; i++) if (key.values[i] != 0) {
            if (a < 0) a = offset[i] + key.values[i];
            else if (b < 0) b = offset[i] + key.values[i];
            else throw new IllegalArgumentException("Expected WT, single or double");
        }
        if (a < 0) base = value;
        else if (b < 0) single[a] = value - base;
        else pair[a][b] = value - base - single[a] - single[b];
    }

    // Eight lanes preserve the reference FP32 grouping on small pair tables.
    private float sum(int n) {
        float value = 0;
        int i = 0;
        if (n >= 8) {
            i = 8;
            for (; i+8 <= n; i += 8)
                for (int j = 0; j < 8; j++) terms[j] += terms[i+j];
            value = ((terms[0]+terms[1])+(terms[2]+terms[3]))
                  + ((terms[4]+terms[5])+(terms[6]+terms[7]));
        }
        for (; i < n; i++) value += terms[i];
        return value;
    }

    float value(Key key) {
        int[] x = key.values;
        for (int i = 0; i < x.length; i++) terms[i] = single[offset[i]+x[i]];
        float linear = base + sum(x.length);
        int n = 0;
        for (int i = 0; i < x.length; i++) {
            float[] row = pair[offset[i]+x[i]];
            for (int j = i+1; j < x.length; j++) terms[n++] = row[offset[j]+x[j]];
        }
        return linear + sum(n);
    }

    float strength(int i, int j, int[] sizes) {
        float sum = 0;
        for (int a = 1; a < sizes[i]; a++) for (int b = 1; b < sizes[j]; b++) {
            float v = (float)Math.tanh(pair[offset[i]+a][offset[j]+b]);
            sum += v*v;
        }
        // Common zero-padded alphabet width. The scale cancels on normalization.
        return (float)Math.sqrt(sum / 400f);
    }
}
