/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import edu.duke.cs.osprey.gpu.cuda.Gpus;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.*;
import static java.math.BigInteger.*;
import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named="packstar.test.beakGpu", matches="true")
class TestBeakGpu {
    @Test void gpuMatchesEnumerationAndResumes(@TempDir Path dir) throws Exception {
        for (var precision : BeakPrecision.values()) checkGpu(dir, precision);
    }

    private void checkGpu(Path dir, BeakPrecision precision) throws Exception {
        var devices = Gpus.get().getGpus();
        assertFalse(devices.isEmpty());
        var model = TestBeak.model(8);
        var policy = new BeakPolicy(new int[]{2,2,2,2}, 7);
        var keys = policy.initial();
        byte[] signature = model.contract(7,113,true,precision);
        for (int pass = 0; pass < 2; pass++) {
            try (var journal = new BeakJournal(dir.resolve("test-" + precision),signature,precision);
                 var scorer = new BeakScorer(model,journal,devices,113,60,1e9,precision)) {
                assertNull(scorer.score(keys,false));
                for (var key : keys) for (int s = 0; s < 3; s++)
                    assertEquals(TestBeak.exact(model.states[s],key.values), scorer.values(key)[s],precision == BeakPrecision.FP32 ? 1e-5 : 1e-10);
                if (pass == 0) {
                    assertTrue(journal.written > 0);
                    for (var worker : scorer.report()) {
                        assertTrue((long)worker.get("device_groups") > 0);
                        var cuda = (Map<?,?>)worker.get("cuda");
                        assertEquals(precision.module, cuda.get("kernel_module"));
                        assertEquals(precision.bytes, cuda.get("scalar_bytes"));
                    }
                } else assertEquals(0,journal.written);
            }
        }
    }

    @Test void testBatchedKernelsAndWideOrigins() throws Exception {
        for (var precision : BeakPrecision.values()) kernels(precision);
    }

    private void kernels(BeakPrecision precision) throws Exception {
        double tol = precision == BeakPrecision.FP32 ? 1e-5 : 1e-10;
        var model = TestBeak.model(8);
        var device = Gpus.get().getGpus().get(0);
        try (var gpu = new BeakRuntime(model,device,precision)) {
            var batch = new ArrayList<BeakRuntime.Request>();
            for (int[] x : new int[][]{{0,0,0,0},{1,0,0,0},{0,0,1,0}})
                batch.add(new BeakRuntime.Request(0,x,ZERO,1000000));
            double[] result = gpu.execute(batch);
            for (int i = 0; i < result.length; i++)
                assertEquals(TestBeak.exact(model.states[0],batch.get(i).seq()),result[i],tol);
            assertArrayEquals(result, gpu.execute(batch),1e-12);
            assertTrue(gpu.hits > 0);
        }

        int[] axes = java.util.stream.IntStream.range(0,29).toArray();
        var wide = new BeakModel(new String[29],new String[29][],new BeakModel.State[]{
            TestBeak.state(axes,10),model.states[1],model.states[2]});
        try (var cpu = new BeakRuntime(wide,null,precision); var gpu = new BeakRuntime(wide,device,precision)) {
            var req = new BeakRuntime.Request(0,new int[29],ONE.shiftLeft(63).add(TEN),511);
            assertArrayEquals(cpu.execute(List.of(req)),gpu.execute(List.of(req)),precision == BeakPrecision.FP32 ? .01 : 1e-10);
        }

        var large = TestBeak.model(17);
        large.states[0].domains[3][0] = new int[]{0};
        large.states[0].domains[3][1] = new int[]{1,2};
        try (var gpu = new BeakRuntime(large,device,precision)) {
            int[] x = {0,0,0,1};
            var req = new BeakRuntime.Request(0,x,ZERO,1000000);
            assertEquals(TestBeak.exact(large.states[0],x),gpu.execute(List.of(req))[0],tol);
            assertTrue(gpu.cuda.demand.launches[4] > 0);
        }
    }
}
