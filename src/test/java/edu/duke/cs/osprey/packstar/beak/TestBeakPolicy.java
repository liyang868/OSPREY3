/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.util.*;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.*;

class TestBeakPolicy {
    @Test void anchoredBetheAndKernel() {
        var model = TestBeak.model(2);
        var sizes = new int[]{2,2,2,2};
        var warm = new BeakPolicy(sizes,7).initial();
        var f2 = new PairProjection(sizes);
        for (var k : warm) f2.add(k, Arrays.stream(k.values).sum());
        var gp = new K3Posterior(model,f2,warm,sizes);
        var all = new Key(new int[]{1,1,1,1});
        assertEquals(4f, f2.value(all));
        for (Key k : warm) {
            assertEquals(0f, gp.contrast(k), 1e-5);
            assertEquals(0f, gp.shared(k,all));
        }
        assertEquals(1f,gp.shared(all,all),1e-6);
        var triple = new Key(new int[]{1,1,1,0});
        var p = gp.predict(List.of(all,triple));
        float y = p.mean()[0]+2;
        float expected = p.mean()[1] + p.cov()[0][1]*(y-p.mean()[0])/p.cov()[0][0];
        gp.append(p,0,all,y);
        var updated = gp.predict(List.of(triple));
        assertEquals(expected, updated.mean()[0], 1e-5);
        assertTrue(updated.cov()[0][0]>0);
    }

    @Test void betheMatchesIndependentFactorsWithReorderedProjections() {
        var model = TestBeak.model(3);
        for (var st : model.states) {
            st.matrix.setConstTerm(0);
            for (int i = 0; i < st.global.length; i++) for (int j = 0; j < i; j++)
                for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++)
                    st.matrix.setPairwise(i,a,j,b,0.);
        }
        var prior = new BethePrior(model);
        for (int[] x : new int[][]{{0,0,0,1},{1,0,1,1},{0,0,0,0}}) {
            double expected = TestBeak.exact(model.states[0],x)-TestBeak.exact(model.states[1],x)
                -TestBeak.exact(model.states[2],x);
            assertEquals(expected, prior.value(new Key(x)), 2e-5);
        }
    }

    @Test void singleStepAndConditionalRetentionAreSeparate() {
        assertTrue(Float.isFinite(BeakDecision.logEi(-100,1)));
        assertEquals(.39894228, Math.exp(BeakDecision.logEi(0,1)),1e-6);
        var p = new K3Posterior.Prediction(new float[]{-100,-80,-90},
            new float[][]{{1,0,0},{0,1,0},{0,0,1}},null,null,null);
        var menu = List.of(new Key(new int[]{0}),new Key(new int[]{1}),new Key(new int[]{2}));
        int pick = BeakDecision.choose(p,0);
        assertEquals(1,pick);
        var parent = new Key(new int[]{3});
        var retained = BeakDecision.retain(p,pick,0,menu,Map.of(menu.get(2),parent));
        assertEquals(Map.of(menu.get(2),parent),retained.carry());
        assertEquals(List.of(parent),retained.regions());
    }

    @Test void mixedAlphabetAndFixedPositions() {
        var model = TestBeak.model(2);
        // Make position 1 fixed. With three binary axes one unseen point remains.
        var policy = new BeakPolicy(new int[]{2,1,2,2},0);
        for (Key k : policy.initial()) policy.observe(k,1,true);
        assertEquals(List.of(new Key(new int[]{1,0,1,1})),policy.menu(model));
        policy.observe(policy.choice(),1,false);
        assertTrue(policy.menu(model).isEmpty());
    }

    @Test void fullMenusReplayWithNoPaidCandidates() {
        int[] axes = IntStream.range(0,8).toArray();
        int[] sizes = new int[8];
        Arrays.fill(sizes,2);
        var model = new BeakModel(new String[8],new String[8][],new State[]{
            TestBeak.state(axes,2), TestBeak.state(axes,2), TestBeak.state(new int[0],2)});
        var a = new BeakPolicy(sizes,7);
        var b = new BeakPolicy(sizes,7);
        Set<Key> seen = new HashSet<>(a.initial());
        for (Key k : a.initial()) {
            a.observe(k,0,true);
            b.observe(k,0,true);
        }
        for (int q = 0; q < 12; q++) {
            var menu = a.menu(model);
            assertEquals(menu,b.menu(model));
            assertEquals(60,new HashSet<>(menu).size());
            assertTrue(Collections.disjoint(menu,seen));
            assertEquals(a.choice(),b.choice());
            seen.add(a.choice());
            a.observe(a.choice(),q,false);
            b.observe(b.choice(),q,false);
        }
    }
}
