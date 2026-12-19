/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.util.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;

/** Online GP for the discrepancy from F2 + H. The factor is kept at unit
 * scale. The inverse-gamma posterior multiplier affects predictions only. */
final class K3Posterior {
    private final BethePrior prior;
    private final PairProjection low, f2;
    private final Map<Key,Float> contrasts = new HashMap<>();
    private final float[][][] triple;
    private final float[] subset;
    private final int[] matching;
    private final List<Row> history = new ArrayList<>();
    private float sse;
    private record Row(Key key, float h, float[] factor, float white) {}
    record Prediction(float[] mean, float[][] cov, float[] h, float[][] solved, float[] diagonal) {}

    K3Posterior(BeakModel model, PairProjection f2, List<Key> initial, int[] sizes) {
        this.f2 = f2;
        prior = new BethePrior(model);
        low = new PairProjection(sizes);
        for (Key key : initial) low.add(key, prior.value(key));
        int n = sizes.length;
        matching = new int[n];
        triple = new float[n][n][];
        float total = 0;
        int count = 0;
        float[][] links = new float[n][n];
        for (int i = 0; i < n; i++) for (int j = i+1; j < n; j++)
            links[i][j] = low.strength(i, j, sizes);
        for (int i = 0; i < n; i++) for (int j = i+1; j < n; j++) {
            triple[i][j] = new float[n];
            for (int k = j+1; k < n; k++) {
                float a = links[i][j], b = links[i][k], c = links[j][k];
                total += triple[i][j][k] = a*b+a*c+b*c;
                count++;
            }
        }
        for (int i = 0; i < n; i++) for (int j = i+1; j < n; j++)
            for (int k = j+1; k < n; k++)
                triple[i][j][k] = total == 0 ? 1f/count : .5f*(1f/count + triple[i][j][k]/total);
        // Constant-time subset lookup for small designs. Wide inputs use
        // the same triple sum directly without an exponential allocation.
        subset = n <= 12 ? new float[1 << n] : null;
        if (subset != null) for (int mask = 0; mask < subset.length; mask++) {
            int m = 0;
            for (int i = 0; i < n; i++) if ((mask & (1 << i)) != 0) matching[m++] = i;
            subset[mask] = sum(m);
        }
    }

    float link(int i, int j, int[] sizes) { return low.strength(i, j, sizes); }

    private float sum(int m) {
        float v = 0;
        for (int i = 0; i < m; i++) for (int j = i+1; j < m; j++)
            for (int k = j+1; k < m; k++)
                v += triple[matching[i]][matching[j]][matching[k]];
        return v;
    }

    float shared(Key a, Key b) {
        int mask = 0, m = 0;
        for (int i = 0; i < a.values.length; i++)
            if (a.values[i] != 0 && a.values[i] == b.values[i]) {
                if (subset != null) mask |= 1 << i;
                else matching[m++] = i;
            }
        return subset == null ? sum(m) : subset[mask];
    }

    float contrast(Key key) {
        return contrasts.computeIfAbsent(key, k -> prior.value(k) - low.value(k));
    }

    Prediction predict(List<Key> keys) {
        int n = keys.size();
        float[] mean = new float[n], h = new float[n], diagonal = new float[n];
        float[][] cov = new float[n][n], solved = new float[history.size()][n];
        for (int j = 0; j < n; j++) {
            Key key = keys.get(j);
            float r = contrast(key);
            h[j] = .5f*(float)Math.tanh(r);
            mean[j] = f2.value(key) + r;
            for (int k = 0; k <= j; k++)
                cov[j][k] = shared(key,keys.get(k)) + h[j]*h[k];
            cov[j][j] += .01f;
        }
        // Solve L V = K(history, menu) one row at a time, then subtract V'V.
        float[] correction = new float[n];
        float[][] reduction = new float[n][n];
        for (int t = 0; t < history.size(); t++) {
            Row row = history.get(t);
            float[] v = solved[t];
            for (int j = 0; j < n; j++) v[j] = shared(row.key,keys.get(j)) + row.h*h[j];
            for (int k = 0; k < t; k++) {
                float[] previous = solved[k];
                float weight = row.factor[k];
                for (int j = 0; j < n; j++) v[j] -= weight*previous[j];
            }
            for (int j = 0; j < n; j++) {
                v[j] /= row.factor[t];
                correction[j] += row.white*v[j];
                for (int k = 0; k <= j; k++) reduction[j][k] += v[j]*v[k];
            }
        }
        float scale = (4 + sse)/(4 + history.size());
        for (int j = 0; j < n; j++) {
            mean[j] += correction[j];
            diagonal[j] = cov[j][j] - reduction[j][j];
            for (int k = 0; k <= j; k++)
                cov[k][j] = cov[j][k] = (cov[j][k] - reduction[j][k])*scale;
            if (!Float.isFinite(mean[j]) || !(cov[j][j] > 0) || !Float.isFinite(cov[j][j]))
                throw new ArithmeticException("Invalid BEAK* prediction");
        }
        return new Prediction(mean, cov, h, solved, diagonal);
    }

    void append(Prediction p, int pick, Key key, float y) {
        int t = history.size();
        float[] row = new float[t+1];
        for (int k = 0; k < t; k++) row[k] = p.solved[k][pick];
        row[t] = (float)Math.sqrt(p.diagonal[pick]);
        float white = (y-p.mean[pick])/row[t];
        sse += white*white;
        if (!Float.isFinite(sse)) throw new ArithmeticException("Invalid BEAK* variance scale");
        history.add(new Row(key, p.h[pick], row, white));
    }
}
