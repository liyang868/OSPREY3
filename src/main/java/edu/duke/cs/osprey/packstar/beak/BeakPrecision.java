/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import com.sun.jna.Native;
import com.sun.jna.Platform;
import java.util.Locale;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.RT;

/** Numeric contract for a whole run. The OSPREY matrix API, result objects
 * and dispatcher use doubles as lossless carriers for either precision.
 * In FP32 mode operands are narrowed before every arithmetic operation. */
enum BeakPrecision {
    FP32("beak32", Float.BYTES), FP64("beak", Double.BYTES);

    final String module;
    final int bytes;

    BeakPrecision(String module, int bytes) {
        this.module = module;
        this.bytes = bytes;
    }

    static BeakPrecision configured() {
        String choice = System.getProperty("packstar.beak.precision", "fp32");
        return switch (choice.toLowerCase(Locale.ROOT)) {
            case "fp32" -> FP32;
            case "fp64" -> FP64;
            default -> throw new IllegalArgumentException("packstar.beak.precision must be fp32 or fp64");
        };
    }

    double cast(double x) { return this == FP32 ? (float)x : x; }
    double plus(double x, double y) { return this == FP32 ? (float)x + (float)y : x + y; }
    double minus(double x, double y) { return this == FP32 ? (float)x - (float)y : x - y; }
    double weight(double energy) { return this == FP32 ? -(float)energy / (float)RT : -energy / RT; }

    double logAdd(double x, double y) {
        if (this == FP64) return BeakRuntime.add(x, y);
        float a = (float)x, b = (float)y;
        if (a == Float.NEGATIVE_INFINITY || b == Float.NEGATIVE_INFINITY) return Math.max(a,b);
        return Math.max(a,b) + FloatMath.log1pf(FloatMath.expf(-Math.abs(a-b)));
    }
}

/** JDK 17 Math exposes double-valued transcendentals. Use the platform
 * single-precision entry points through OSPREY's existing JNA dependency. */
final class FloatMath {
    private FloatMath() {}
    static { Native.register(Platform.MATH_LIBRARY_NAME); }
    static native float expf(float x);
    static native float log1pf(float x);
    static native float sqrtf(float x);
    static native float erfcf(float x);
}
