/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

/** PCG XSL RR 128/64 with SeedSequence([seed, round, stream]).
 * The 32-bit half-word order, bounded draws and permutation all matter for
 * reproducing the reference edgeAll menu. Integer overflow here is deliberate.
 */
final class MenuRandom {
    private static final long LOW = 0x4385df649fccf645L, HIGH = 0x2360ed051fc65da4L;
    private long hi, lo, incHi, incLo, spare;
    private boolean buffered;

    MenuRandom(int seed, int round, int stream) {
        int[] pool = {seed, round, stream, 0};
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

    void shuffle(int[] values) {
        for (int i = values.length - 1; i > 0; i--) {
            int mask = Integer.highestOneBit(i) * 2 - 1;
            int j;
            do { j = (int)half() & mask; } while (j > i);
            int tmp = values[i];
            values[i] = values[j];
            values[j] = tmp;
        }
    }
}
