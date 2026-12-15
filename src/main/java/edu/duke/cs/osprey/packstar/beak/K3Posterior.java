/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.util.*;
import org.apache.commons.math3.linear.CholeskyDecomposition;
import org.apache.commons.math3.linear.MatrixUtils;

/** Only paid residuals enter this posterior. Solve all candidate right-hand
 * sides together so each element of the triangle is read once per round. */
final class K3Posterior {
    private static final double NOISE = 1.000001;
    private final List<int[]> history = new ArrayList<>();
    private final List<Double> residual = new ArrayList<>();
    private final List<double[]> lower = new ArrayList<>();
    private double[] white = new double[64];
    private final double[] profile;
    int rechecks;

    K3Posterior(int[] sizes) {
        // Expected number of active triples under a uniform draw. This is
        // choose(d,3)*((c-1)/c)^3 for equal alphabet sizes.
        double singles = 0, pairs = 0, triples = 0;
        for (int c : sizes) {
            double p = (c - 1.) / c;
            triples += pairs * p;
            pairs += singles * p;
            singles += p;
        }
        profile = new double[sizes.length + 1];
        if (triples > 0) for (int i = 3; i < profile.length; i++)
            profile[i] = 400. * i * (i - 1) * (i - 2) / (6 * triples);
    }

    int size() { return history.size(); }

    private double kernel(int[] x, int[] y) {
        int matches = 0;
        for (int i = 0; i < x.length; i++) if (x[i] != 0 && x[i] == y[i]) matches++;
        return profile[matches];
    }

    void append(int[] x, double error) {
        int n = size();
        double[] row = new double[n+1];
        double pivot = kernel(x,x) + NOISE;
        double w = error;
        for (int i = 0; i < n; i++) {
            double v = kernel(history.get(i), x);
            double[] l = lower.get(i);
            for (int j = 0; j < i; j++) v -= l[j] * row[j];
            row[i] = v / l[i];
            pivot -= row[i] * row[i];
            w -= row[i] * white[i];
        }
        history.add(x);
        residual.add(error);
        if (n == white.length) white = Arrays.copyOf(white, 2*n);
        row[n] = Math.sqrt(pivot);
        white[n] = w / row[n];
        if (pivot > 0 && Double.isFinite(white[n])) lower.add(row);
        else rebuild();
    }

    private void rebuild() {
        rechecks++;
        int n = size();
        if (n == 0) return;
        double[][] k = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) k[i][j] = k[j][i] = kernel(history.get(i), history.get(j));
            k[i][i] += NOISE;
        }
        var l = new CholeskyDecomposition(MatrixUtils.createRealMatrix(k)).getL();
        lower.clear();
        for (int i = 0; i < n; i++) {
            double[] row = Arrays.copyOf(l.getRow(i), i + 1);
            lower.add(row);
            double w = residual.get(i);
            for (int j = 0; j < i; j++) w -= row[j] * white[j];
            white[i] = w / row[i];
        }
    }

    static double ei(double diff, double variance) {
        if (variance <= 1e-12) return Math.max(0, diff);
        double sd = Math.sqrt(variance), z = diff / sd;
        double t = 1 / (1 + .2316419 * Math.abs(z));
        double pdf = Math.exp(-.5 * z * z) / Math.sqrt(2 * Math.PI);
        double tail = pdf * t * (.319381530 + t * (-.356563782 + t * (1.781477937
            + t * (-1.821255978 + t * 1.330274429))));
        return Math.max(0, diff * (z >= 0 ? 1-tail : tail) + sd * pdf);
    }

    int choose(int[][] inputs, double[] base, double best) {
        for (int pass = 0; pass < 2; pass++) {
            int m = inputs.length;
            double[] mu = base.clone(), var = new double[m];
            double[][] solved = new double[size()][m];
            for (int a = 0; a < m; a++) var[a] = kernel(inputs[a], inputs[a]);
            for (int i = 0; i < size(); i++) {
                double[] row = lower.get(i), v = solved[i];
                for (int a = 0; a < m; a++) v[a] = kernel(inputs[a], history.get(i));
                for (int j = 0; j < i; j++) {
                    double coeff = row[j];
                    double[] prev = solved[j];
                    for (int a = 0; a < m; a++) v[a] -= coeff * prev[a];
                }
                for (int a = 0; a < m; a++) {
                    v[a] /= row[i];
                    mu[a] += white[i] * v[a];
                    var[a] -= v[a] * v[a];
                }
            }
            boolean valid = true;
            int winner = -1;
            double top = -1, second = -1;
            for (int a = 0; a < m; a++) {
                double score = ei(mu[a] - best, var[a]);
                valid &= Double.isFinite(score) && var[a] >= -1e-8;
                if (score > top) {
                    winner = a;
                    second = top;
                    top = score;
                } else second = Math.max(second, score);
            }
            if (valid && (pass == 1 || top - second > 1e-10 * Math.max(1, top))) return winner;
            if (pass == 0) rebuild();
        }
        throw new ArithmeticException("Invalid K3 posterior after refactorization");
    }
}
