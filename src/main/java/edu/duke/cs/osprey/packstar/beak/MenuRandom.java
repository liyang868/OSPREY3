/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

/** One PCG XSL RR 128/64 stream per search. Integer overflow is intentional. */
final class MenuRandom {
    private static final long LOW = 0x4385df649fccf645L, HIGH = 0x2360ed051fc65da4L;
    private long hi, lo, incHi, incLo, spare;
    private boolean buffered;

    MenuRandom(int seed) {
        int[] pool = {seed, 0, 0, 0};
        int hash = 0x43b0d7e5;
        for (int i = 0; i < 4; i++) {
            int a = (pool[i] ^ hash) * (hash *= 0x931e8875);
            pool[i] = a ^ (a >>> 16);
        }
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) if (i != j) {
            int a = (pool[i] ^ hash) * (hash *= 0x931e8875);
            int b = 0xca01f9dd * pool[j] - 0x4973f715 * (a ^ (a >>> 16));
            pool[j] = b ^ (b >>> 16);
        }
        hash = 0x8b51f9dd;
        long[] words = new long[4];
        for (int i = 0; i < 8; i++) {
            int a = (pool[i % 4] ^ hash) * (hash *= 0x58f38ded);
            words[i / 2] |= Integer.toUnsignedLong(a ^ (a >>> 16)) << (32 * (i % 2));
        }
        incHi = (words[2] << 1) | (words[3] >>> 63);
        incLo = (words[3] << 1) | 1;
        add(words[0], words[1]);
        add(incHi, incLo);
        next();
    }

    private static long high(long a, long b) {
        return Math.multiplyHigh(a, b) + ((a >> 63) & b) + ((b >> 63) & a);
    }

    private void add(long a, long b) {
        lo += b;
        hi += a + (Long.compareUnsigned(lo, b) < 0 ? 1 : 0);
    }

    private long next() {
        hi = high(lo, LOW) + hi * LOW + lo * HIGH;
        lo *= LOW;
        add(incHi, incLo);
        return Long.rotateRight(hi ^ lo, (int)(hi >>> 58));
    }

    private long half() {
        buffered = !buffered;
        if (!buffered) return spare;
        long value = next();
        spare = value >>> 32;
        return value & 0xffffffffL;
    }

    long below(long bound) {
        if (bound < 1) throw new IllegalArgumentException("Empty draw");
        if (bound == 1) return 0;
        if (bound <= 1L << 32) {
            long product;
            do { product = half() * bound; } while ((product & 0xffffffffL) < (1L << 32) % bound);
            return product >>> 32;
        }
        long value;
        do { value = next(); }
        while (Long.compareUnsigned(value * bound, Long.remainderUnsigned(-bound, bound)) < 0);
        return high(value, bound);
    }

    float uniform() { return (half() >>> 8) * 0x1.0p-24f; }
    double probability() { return (next() >>> 11) * 0x1.0p-53; }

    // Equal-area, 256-layer normal ziggurat. Generate the tables once
    // from the Gaussian density, rounding the widths to the 23-bit grid.
    private static final float[] WIDTH = new float[256], DENSITY = new float[256];
    private static final int[] LIMIT = new int[256];
    private static final double R = 3.654152885361009;
    static {
        double area = 0.004928673233974655, x = R;
        double f = Math.exp(-0.5*x*x);
        int grid = 1 << 23;
        WIDTH[0] = (float)(area/f/grid);
        LIMIT[0] = (int)(x*f/area*grid);
        DENSITY[0] = 1;
        for (int i = 255; i > 0; i--) {
            WIDTH[i] = (float)(x/grid);
            DENSITY[i] = (float)f;
            if (i > 1) {
                f += area/x;
                double inner = Math.sqrt(-2*Math.log(f));
                LIMIT[i] = (int)(inner/x*grid);
                x = inner;
            }
        }
    }

    float normal() {
        while (true) {
            int bits = (int)half(), layer = bits & 255, distance = bits >>> 9;
            float x = distance * WIDTH[layer];
            if ((bits & 256) != 0) x = -x;
            if (distance < LIMIT[layer]) return x;
            if (layer == 0) {
                float tail, y;
                do {
                    tail = -(float)(1/R) * (float)Math.log1p(-uniform());
                    y = -(float)Math.log1p(-uniform());
                } while (2*y <= tail*tail);
                return ((distance & 256) == 0 ? 1 : -1) * ((float)R + tail);
            }
            float f = DENSITY[layer] + uniform()*(DENSITY[layer-1] - DENSITY[layer]);
            if (f < (float)Math.exp(-.5f*x*x)) return x;
        }
    }
}
