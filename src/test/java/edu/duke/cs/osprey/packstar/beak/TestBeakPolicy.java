/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.util.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TestBeakPolicy {
    private long code(BeakModel.Key key, int c) {
        long result = 0;
        for (int i = key.values.length - 1; i >= 0; i--) result = result * c + key.values[i];
        return result;
    }

    // Reference hashes cover every ordered candidate followed by the chosen
    // index in each of eight rounds, encoded as big-endian signed longs.
    private void replay(int d, int c, String expected) throws Exception {
        int[] sizes = new int[d];
        Arrays.fill(sizes, c);
        var policy = new BeakPolicy(sizes, 7);
        for (var key : policy.initial()) policy.observe(key, (code(key,c)*37+11)%101, true);
        var hash = MessageDigest.getInstance("SHA-256");
        for (int q = 0; q < 8; q++) {
            var menu = policy.menu();
            assertEquals(60, new HashSet<>(menu).size());
            long chosen = code(policy.choose(menu),c);
            for (var key : menu) hash.update(ByteBuffer.allocate(8).putLong(code(key,c)).array());
            hash.update(ByteBuffer.allocate(8).putLong(chosen).array());
            policy.observe(menu.stream().filter(key -> code(key,c)==chosen).findFirst().orElseThrow(),
                (chosen*37+11)%101, false);
        }
        assertEquals(expected, HexFormat.of().formatHex(hash.digest()));
    }

    @Test void referenceMenusAndSelections() throws Exception {
        replay(8,2,"c88790015446e504eb0dd84ea26f978397a402fae7d0949de47e38064d3dffb2");
        replay(6,4,"9d19a49d08f5ebb331b26e531e728459e4cef254096483520914dcf4940b426a");
        replay(8,20,"366e7037bd3703e547de47903dca6aa2253728b38f688f3f22f21c012a248e0f");
    }

    @Test void mixedAlphabetAndFixedPositions() {
        var policy = new BeakPolicy(new int[]{2,1,3,2}, 0);
        var warm = policy.initial();
        assertEquals(10, warm.size());
        for (var key : warm) policy.observe(key, 1, true);
        for (int left = 2; left > 0; left--) {
            var menu = policy.menu();
            assertEquals(left, menu.size());
            var chosen = policy.choose(menu);
            assertEquals(0, chosen.values[1]);
            assertEquals(1, policy.f2(chosen));
            policy.observe(chosen, 1, false);
        }
        assertTrue(policy.menu().isEmpty());
    }
}
