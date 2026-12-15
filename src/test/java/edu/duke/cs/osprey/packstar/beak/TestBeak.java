/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import com.fasterxml.jackson.databind.ObjectMapper;
import edu.duke.cs.osprey.ematrix.EnergyMatrix;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.math.BigInteger;
import java.nio.file.*;
import java.util.*;
import static java.math.BigInteger.*;
import static org.junit.jupiter.api.Assertions.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.*;
import static edu.duke.cs.osprey.packstar.beak.BeakJournal.*;

class TestBeak {
    static State state(int[] global, int count) {
        int[] sizes = new int[global.length];
        Arrays.fill(sizes, count + 1);
        EnergyMatrix matrix = new EnergyMatrix(global.length, sizes, 0);
        matrix.setConstTerm(.71);
        int[][][] domains = new int[global.length][][];
        for (int i = 0; i < global.length; i++) {
            domains[i] = new int[][]{new int[count], {count}};
            for (int a = 0; a < count; a++) domains[i][0][a] = count-1-a;
            for (int a = 0; a <= count; a++) {
                matrix.setOneBody(i,a,.03*(i-a));
                for (int j = 0; j < i; j++) for (int b = 0; b <= count; b++)
                    matrix.setPairwise(i,a,j,b,.01*(i+a)*(j-b));
            }
        }
        return new State(matrix,global,domains);
    }

    static BeakModel model(int count) {
        String[][] alphabet = {{"X","Y"},{"X","Y"},{"X","Y"},{"X","Y"}};
        return new BeakModel(new String[]{"a","b","c","d"}, alphabet, new State[]{
            state(new int[]{0,1,2,3},count), state(new int[]{3,0},count), state(new int[]{2,1},count)});
    }

    static double exact(State st, int[] seq) {
        return Math.log(enumerate(st, st.rows(seq), new int[st.global.length], 0, st.matrix.getConstTerm()));
    }

    private static double enumerate(State st, int[][] rows, int[] rc, int i, double e) {
        if (i == rows.length) return Math.exp(-e / RT);
        double sum = 0;
        for (int r : rows[i]) {
            rc[i] = r;
            double value = e + st.matrix.getOneBody(i,r);
            for (int j = 0; j < i; j++) value += st.matrix.getPairwise(i,r,j,rc[j]);
            sum += enumerate(st,rows,rc,i+1,value);
        }
        return sum;
    }

    @Test void widePlanDoesNotEnumerateTheProduct() {
        int[] sizes = new int[29];
        Arrays.fill(sizes, 10);
        var plans = new BeakPlan();
        var layout = plans.get(sizes,0,17003);
        assertEquals(TEN.pow(29), layout.volume());
        assertSame(layout, plans.get(sizes.clone(),0,17003));
        assertTrue(layout.tile(ONE.shiftLeft(63)).work() <= 17003);
        var last = layout.tile(layout.blocks().subtract(ONE));
        assertEquals(layout.m(), last.m().start().add(valueOf(last.m().length())));
        assertEquals(layout.k(), last.k().start().add(valueOf(last.k().length())));
        assertThrows(IllegalArgumentException.class, () -> layout.tile(layout.blocks()));
    }

    @Test void missingBlocksOnlyAndProjectionReuse(@TempDir Path dir) throws Exception {
        var model = model(3);
        var key = new Key(new int[4]);
        var id = new Id(0,key);
        var path = dir.resolve("progress");
        byte[] signature = model.contract(7, 1, false);
        try (var journal = new BeakJournal(path, signature);
             var runtime = new BeakRuntime(model,null)) {
            var parts = new ArrayList<Part>();
            for (int b = 80; b >= 0; b -= 2) {
                var r = new BeakRuntime.Request(0,key.values,valueOf(b),1);
                parts.add(new Part(id, r.block(), 1, runtime.execute(List.of(r))[0]));
            }
            journal.commit(parts);
        }
        Files.write(path, new byte[]{1,2,3}, StandardOpenOption.APPEND);
        try (var journal = new BeakJournal(path,signature);
             var scorer = new BeakScorer(model,journal,List.of(),1,60,1e6)) {
            var second = new Key(new int[]{0,1,0,0});
            assertNull(scorer.score(List.of(key,second),false));
            assertEquals(41, journal.restored);
            assertEquals(40 + 9 + 9 + 27 + 3, journal.written);
            for (var seq : List.of(key,second)) for (int s = 0; s < 3; s++)
                assertEquals(exact(model.states[s], seq.values), scorer.values(seq)[s], 1e-11);
        }
        model.states[2].matrix.setConstTerm(.5);
        assertThrows(IOException.class, () -> new BeakJournal(path,model.contract(7,1,false)));
    }

    @Test void admissionPrecedesWork(@TempDir Path dir) throws Exception {
        var model = model(3);
        try (var journal = new BeakJournal(dir.resolve("limit"), model.contract(7,10,false));
             var scorer = new BeakScorer(model,journal,List.of(),10,5,1)) {
            assertEquals("estimated_timeout", scorer.score(List.of(new Key(new int[4])),false));
            assertEquals(0,journal.written);
        }
    }

    @Test void endToEndAndReopen(@TempDir Path dir) throws Exception {
        var model = model(3);
        var search = new BeakSearch(dir, "fixture");
        search.run(model);
        var json = new ObjectMapper();
        var path = dir.resolve("fixture_beak.json").toFile();
        var result = json.readTree(path);
        assertEquals(11,result.get("warm_sequences").asInt());
        assertEquals(5,result.get("search_queries").asInt());
        assertEquals("exhausted",result.get("stop").asText());
        double best = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < 16; i++) {
            int[] x = {i&1,(i>>1)&1,(i>>2)&1,i>>3};
            best = Math.max(best, exact(model.states[0],x)-exact(model.states[1],x)-exact(model.states[2],x));
        }
        assertEquals(best,result.get("em_log_k").asDouble(),1e-11);
        search.run(model);
        var restored = json.readTree(path);
        assertEquals(0,restored.get("new_blocks").asLong());
        assertEquals(result.get("sequence"),restored.get("sequence"));
    }
}
