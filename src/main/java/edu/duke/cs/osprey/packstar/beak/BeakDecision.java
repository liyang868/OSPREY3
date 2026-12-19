/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.util.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;
import static edu.duke.cs.osprey.packstar.beak.K3Posterior.Prediction;

/** One-step EI makes the only paid choice. Conditional EI is used solely
 * to keep candidates and centers for the next round. */
final class BeakDecision {
    // Inverse normal CDF at the nine FP32 equal-mass interval midpoints.
    private static final float[] Z = {-1.5932188f, -.96742153f, -.5894558f, -.28221613f,
        0, .28221613f, .5894558f, .9674215f, 1.5932186f};

    static float logEi(float delta, float sd) {
        float z = delta / sd;
        if (z < -6) {
            float square = z*z, t = 1/square;
            float series = 1 + t*(-3 + t*(15 + t*(-105 + 945*t)));
            return -.5f*square - .91893853f + (float)Math.log(t*series) + (float)Math.log(sd);
        }
        float cdf = .5f * FloatMath.erfcf(-z*.70710678f);
        float value = z*cdf + .39894228f*(float)Math.exp(-.5f*z*z);
        return (float)Math.log(value) + (float)Math.log(sd);
    }

    static int choose(Prediction p, float best) {
        int pick = 0;
        float top = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < p.mean().length; i++) {
            float ei = logEi(p.mean()[i]-best, (float)Math.sqrt(p.cov()[i][i]));
            if (Float.isNaN(ei)) throw new ArithmeticException("Invalid expected improvement");
            if (ei > top) {
                pick = i;
                top = ei;
            }
        }
        return pick;
    }

    record Retained(Map<Key,Key> carry, List<Key> regions) {}

    static Retained retain(Prediction p, int pick, float best, List<Key> menu, Map<Key,Key> origins) {
        var carry = new LinkedHashMap<Key,Key>();
        var curves = new LinkedHashMap<Key,float[]>();
        if (menu.size() == 1) return new Retained(carry,List.of());
        float[] mu = p.mean();
        float[][] cov = p.cov();
        float sd = (float)Math.sqrt(cov[pick][pick]);
        for (int k = 0; k < Z.length; k++) {
            float target = Math.max(best, mu[pick]+sd*Z[k]);
            int winner = -1;
            float top = Float.NEGATIVE_INFINITY;
            for (int j = 0; j < menu.size(); j++) {
                Key parent = origins.get(menu.get(j));
                float[] curve = parent == null ? null : curves.computeIfAbsent(parent, ignored -> {
                    float[] values = new float[Z.length];
                    Arrays.fill(values, Float.NEGATIVE_INFINITY);
                    return values;
                });
                if (j == pick) continue;
                float slope = cov[pick][j]/sd;
                float spread = (float)Math.sqrt(Math.max(1e-18f, cov[j][j]-slope*slope));
                float ei = logEi(mu[j]+Z[k]*slope-target, spread);
                if (curve != null) curve[k] = Math.max(curve[k], ei);
                if (winner < 0 || ei > top) {
                    winner = j;
                    top = ei;
                }
            }
            Key key = menu.get(winner);
            carry.put(key, origins.get(key));
        }
        return new Retained(carry, regions(curves));
    }

    // Greedily cover the conditional improvement curves on this menu only.
    private static List<Key> regions(Map<Key,float[]> curves) {
        float max = Float.NEGATIVE_INFINITY;
        for (float[] row : curves.values()) for (float v : row) max = Math.max(max, v);
        if (!Float.isFinite(max)) return List.of();
        for (float[] row : curves.values())
            for (int k = 0; k < Z.length; k++) row[k] = (float)Math.exp(row[k]-max);
        var result = new ArrayList<Key>();
        float[] covered = new float[Z.length];
        while (result.size() < 4) {
            Key pick = null;
            float best = 0;
            for (var entry : curves.entrySet()) {
                float gain = 0;
                for (int k = 0; k < Z.length; k++)
                    gain += Math.max(0, entry.getValue()[k] - covered[k]);
                if (gain > best) {
                    pick = entry.getKey();
                    best = gain;
                }
            }
            if (pick == null) break;
            result.add(pick);
            float[] curve = curves.remove(pick);
            for (int k = 0; k < Z.length; k++) covered[k] = Math.max(covered[k], curve[k]);
        }
        return result;
    }

    /** Condition on the actual observation and draw six joint maximizers
     * from the remaining menu to supply three pairs of jump parents. */
    static Key[] parents(Prediction p, int pick, float score, List<Key> menu, MenuRandom rng) {
        int n = menu.size()-1;
        if (n == 0) return null;
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i < pick ? i : i+1;
        float[][] cov = p.cov(), l = new float[n][n];
        float[] col = cov[pick], mu = new float[n];
        float change = (score - p.mean()[pick])/col[pick];
        float trace = 0;
        for (int i = 0; i < n; i++) {
            int a = idx[i];
            mu[i] = p.mean()[a] + col[a]*change;
            for (int j = 0; j <= i; j++)
                l[i][j] = cov[a][idx[j]] - col[a]*col[idx[j]]/col[pick];
            trace += l[i][i];
        }
        float jitter = 1e-5f*(trace/n);
        Key[] winners = new Key[6];
        float[] top = new float[winners.length];
        float[][] noise = new float[n][winners.length];
        for (int i = 0; i < n; i++) {
            l[i][i] += jitter;
            for (int j = 0; j <= i; j++) {
                float v = l[i][j];
                for (int k = 0; k < j; k++) v -= l[i][k]*l[j][k];
                if (i == j && !(v > 0)) throw new ArithmeticException("Invalid conditional covariance");
                l[i][j] = i == j ? (float)Math.sqrt(v) : v/l[j][j];
            }
            for (int s = 0; s < winners.length; s++) {
                noise[i][s] = rng.normal();
                float draw = 0;
                for (int k = 0; k <= i; k++) draw += l[i][k]*noise[k][s];
                draw += mu[i];
                if (i == 0 || draw > top[s]) {
                    winners[s] = menu.get(idx[i]);
                    top[s] = draw;
                }
            }
        }
        return winners;
    }
}
