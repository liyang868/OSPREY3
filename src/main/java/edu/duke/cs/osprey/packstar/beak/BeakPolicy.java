/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.math.BigInteger;
import java.util.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;

/** A single WT-anchored search. Ordered maps define candidate and tie order.
 * A null origin means a jump, which has no local center to promote. */
final class BeakPolicy {
    static final String VERSION = "beak-wt-bethe-k3-one-step-v1";
    private static final int MENU = 60;
    private final int[] sizes;
    private final BigInteger volume;
    private final MenuRandom rng;
    private final PairProjection f2;
    private final Map<Key,Float> paid = new LinkedHashMap<>();
    private final Map<Key,Float> residual = new HashMap<>();
    private final Set<Key> offered = new HashSet<>();
    private final List<Key> leaders = new ArrayList<>();
    private final List<Pair> pairs = new ArrayList<>();
    private final Map<Key,List<Edit>> neighbors = new HashMap<>();
    private final NavigableSet<Rectangle> rectangles = new TreeSet<>();
    private final Map<Key,Rectangle> archive = new HashMap<>();
    private Map<Key,Key> carry = Map.of();
    private List<Key> regions = List.of();
    private Key recent;
    private Key[] parents;
    private K3Posterior gp;
    private Pending pending;
    private record Pair(int i, int j, float strength) {}
    private record Edit(Key key, int axis) {}
    private record Local(Key key, int axis, float score) {}
    private record Pending(List<Key> menu, int pick, K3Posterior.Prediction prediction) {}

    BeakPolicy(int[] sizes, int seed) {
        this.sizes = sizes.clone();
        rng = new MenuRandom(seed);
        f2 = new PairProjection(sizes);
        BigInteger count = BigInteger.ONE;
        for (int n : sizes) count = count.multiply(BigInteger.valueOf(n));
        volume = count;
    }

    List<Key> initial() {
        List<Key> keys = new ArrayList<>();
        int[] x = new int[sizes.length];
        keys.add(new Key(x));
        for (int i = 0; i < sizes.length; i++) {
            for (int a = 1; a < sizes[i]; a++) {
                x[i] = a;
                keys.add(new Key(x));
            }
            x[i] = 0;
        }
        for (int i = 0; i < sizes.length; i++) for (int j = i+1; j < sizes.length; j++) {
            for (int a = 1; a < sizes[i]; a++) for (int b = 1; b < sizes[j]; b++) {
                x[i] = a;
                x[j] = b;
                keys.add(new Key(x));
            }
            x[i] = x[j] = 0;
        }
        return keys;
    }

    private void initialize(BeakModel model) {
        gp = new K3Posterior(model, f2, List.copyOf(paid.keySet()), sizes);
        for (int i = 0; i < sizes.length; i++) if (sizes[i] > 1)
            for (int j = i+1; j < sizes.length; j++) if (sizes[j] > 1)
                pairs.add(new Pair(i, j, gp.link(i,j,sizes)));
    }

    void observe(Key key, double value, boolean warm) {
        float y = (float)value;
        if (!Float.isFinite(y) || paid.containsKey(key))
            throw new IllegalArgumentException("Expected distinct finite observations");
        if (warm) {
            if (gp != null) throw new IllegalStateException("Initialization already complete");
            f2.add(key,y);
            residual.put(key,0f);
        } else {
            if (pending == null || !pending.menu.get(pending.pick).equals(key))
                throw new IllegalStateException("Unexpected BEAK* observation");
            gp.append(pending.prediction, pending.pick, key, y);
            residual.put(key, y-f2.value(key));
            completeRectangles(key);
            recent = key;
            parents = BeakDecision.parents(pending.prediction, pending.pick, y, pending.menu, rng);
            pending = null;
        }
        paid.put(key,y);
        int at = 0;
        while (at < leaders.size() && paid.get(leaders.get(at)) >= y) at++;
        if (at < 8) {
            leaders.add(at,key);
            if (leaders.size() > 8) leaders.remove(8);
        }
    }

    private List<Edit> near(Key center) {
        return neighbors.computeIfAbsent(center, c -> {
            List<Edit> edits = new ArrayList<>();
            int[] x = c.values.clone();
            for (int i = 0; i < sizes.length; i++) {
                for (int step = 1; step < sizes[i]; step++) {
                    x[i] = (c.values[i]+step) % sizes[i];
                    edits.add(new Edit(new Key(x),i));
                }
                x[i] = c.values[i];
            }
            return edits;
        });
    }

    private static int compareKeys(Key a, Key b) {
        for (int i = a.values.length-1; i >= 0; i--) {
            int cmp = Integer.compare(a.values[i], b.values[i]);
            if (cmp != 0) return cmp;
        }
        return 0;
    }

    private record Rectangle(Key key, Key origin, float score) implements Comparable<Rectangle> {
        public int compareTo(Rectangle other) {
            int cmp = Float.compare(other.score,score);
            if (cmp == 0) cmp = compareKeys(key,other.key);
            return cmp != 0 ? cmp : compareKeys(origin,other.origin);
        }
    }

    // Transfer the residual across the two known edges of a rectangle.
    private record Corner(Key origin, float shift) {}

    private void corner(Map<Key,Corner> batch, Key a, Key b, Key base, int axis) {
        int[] x = b.values.clone();
        x[axis] = a.values[axis];
        Key key = new Key(x);
        if (paid.containsKey(key)) return;
        float shift = residual.get(a)+residual.get(b)-residual.get(base);
        // Within a round keep the first witness of a tied residual. Its
        // origin can become a search center even if the point is not paid.
        Corner old = batch.get(key);
        if (old == null || shift > old.shift) batch.put(key,new Corner(b,shift));
    }

    private void completeRectangles(Key key) {
        Map<Key,Corner> batch = new LinkedHashMap<>();
        var adj = near(key).stream().filter(e -> paid.containsKey(e.key)).toList();
        for (Edit edge : adj) for (Edit other : near(edge.key))
            if (edge.axis != other.axis && paid.containsKey(other.key))
                corner(batch, key, other.key, edge.key, edge.axis);
        for (int i = 0; i < adj.size(); i++) for (int j = i+1; j < adj.size(); j++) {
            Edit a = adj.get(i), b = adj.get(j);
            if (a.axis != b.axis) corner(batch,a.key,b.key,key,a.axis);
        }
        batch.forEach((point,corner) -> {
            Rectangle candidate = new Rectangle(point,corner.origin,f2.value(point)+corner.shift);
            Rectangle old = archive.get(point);
            if (old == null || candidate.compareTo(old) < 0) {
                if (old != null) rectangles.remove(old);
                archive.put(point,candidate);
                rectangles.add(candidate);
            }
        });
    }

    private void offer(Map<Key,Key> menu, Key key, Key origin) {
        // putIfAbsent would overwrite a jump's null parent.
        if (menu.size() < MENU && !paid.containsKey(key) && !menu.containsKey(key))
            menu.put(key,origin);
    }

    private void jump(Map<Key,Key> menu) {
        int[][] x = new int[4][sizes.length];
        for (int[] row : x) for (int i = 0; i < sizes.length; i++) row[i] = (int)rng.below(sizes[i]);
        if (parents != null) {
            int[][] mix = new int[3][sizes.length];
            for (int k = 0; k < 3; k++) for (int i = 0; i < sizes.length; i++)
                mix[k][i] = parents[2*k + (rng.uniform() < .5f ? 0 : 1)].values[i];
            for (int k = 0; k < 3; k++) for (int i = 0; i < sizes.length; i++)
                if (rng.uniform() >= 1f/sizes.length) x[k][i] = mix[k][i];
        }
        for (int[] row : x) offer(menu,new Key(row),null);
    }

    // Draw without replacement. Draw a batch, keep first occurrences in
    // order, then renormalize over the remaining pairs for any missing slots.
    private List<Pair> drawPairs(int centers) {
        int count = Math.min(centers,pairs.size());
        float total = 0;
        for (Pair p : pairs) total += p.strength;
        double[] weights = new double[pairs.size()];
        for (int i = 0; i < weights.length; i++)
            weights[i] = total == 0 ? 1 : (pairs.get(i).strength + total/weights.length)/(2*total);
        var indices = new LinkedHashSet<Integer>();
        while (indices.size() < count) {
            double[] cdf = new double[weights.length];
            double norm = 0;
            for (int i = 0; i < cdf.length; i++) cdf[i] = norm += weights[i];
            int need = count - indices.size();
            for (int k = 0; k < need; k++) {
                double u = rng.probability();
                int i = 0;
                while (cdf[i]/norm <= u) i++;
                indices.add(i);
                weights[i] = 0;
            }
        }
        return indices.stream().map(pairs::get).toList();
    }

    private void offerPair(Map<Key,Key> menu, Key center, Pair p) {
        int[] x = center.values.clone();
        Key winner = null;
        float top = Float.NEGATIVE_INFINITY;
        for (int a = 0; a < sizes[p.i]; a++) if (a != center.values[p.i]) {
            x[p.i] = a;
            for (int b = 0; b < sizes[p.j]; b++) if (b != center.values[p.j]) {
                x[p.j] = b;
                Key key = new Key(x);
                if (paid.containsKey(key) || offered.contains(key) || menu.containsKey(key)) continue;
                float score = f2.value(key);
                if (score > top) {
                    winner = key;
                    top = score;
                }
            }
        }
        if (winner != null) offer(menu,winner,center);
    }

    private void local(Map<Key,Key> menu, List<Key> centers) {
        List<List<Local>> rows = new ArrayList<>();
        for (Key c : centers) {
            List<Local> row = new ArrayList<>();
            for (Edit e : near(c)) if (!paid.containsKey(e.key) && !menu.containsKey(e.key))
                row.add(new Local(e.key, e.axis, f2.value(e.key)+residual.get(c)));
            rows.add(row);
        }
        // Finish an unseen line, preferring the incumbent when possible.
        Local best = null;
        int line = 0;
        for (int i = 0; i < rows.size(); i++) {
            for (Local e : rows.get(i))
                if (!offered.contains(e.key) && (best == null || e.score > best.score)) {
                    best = e;
                    line = i;
                }
            if (i == 0 && best != null) break;
        }
        if (best != null) for (Local e : rows.get(line))
            if (e.axis == best.axis && !offered.contains(e.key)) offer(menu,e.key,centers.get(line));

        for (List<Local> row : rows) row.sort((a,b) -> Float.compare(b.score,a.score));
        for (int pass = 0; pass < 2; pass++) {
            int[] index = new int[rows.size()];
            boolean more = true;
            while (more && menu.size() < MENU) {
                more = false;
                for (int i = 0; i < rows.size(); i++) {
                    List<Local> row = rows.get(i);
                    while (index[i] < row.size()) {
                        Local e = row.get(index[i]++);
                        if (pass == 0 && offered.contains(e.key)) continue;
                        offer(menu,e.key,centers.get(i));
                        more = true;
                        break;
                    }
                }
            }
        }
    }

    private void fill(Map<Key,Key> menu, int target) {
        for (int tries = 0; menu.size() < target && tries < 128; tries++) jump(menu);
        // Near exhaustion, deterministic mixed-radix enumeration bounds retries.
        int[] x = new int[sizes.length];
        while (menu.size() < target) {
            offer(menu,new Key(x),null);
            int i = 0;
            while (i < sizes.length && ++x[i] == sizes[i]) x[i++] = 0;
            if (i == sizes.length && menu.size() < target) throw new IllegalStateException("Volume mismatch");
        }
    }

    List<Key> menu(BeakModel model) {
        if (pending != null) throw new IllegalStateException("Pending BEAK* observation");
        int target = volume.subtract(BigInteger.valueOf(paid.size())).min(BigInteger.valueOf(MENU)).intValueExact();
        if (target == 0) return List.of();
        if (gp == null) initialize(model);
        var menu = new LinkedHashMap<Key,Key>();
        carry.forEach((k,c) -> offer(menu,k,c));
        jump(menu);
        int end = menu.size()+6;
        while (!rectangles.isEmpty() && menu.size() < end) {
            Rectangle r = rectangles.pollFirst();
            archive.remove(r.key);
            offer(menu,r.key,r.origin);
        }
        Set<Key> pool = new LinkedHashSet<>();
        pool.add(leaders.get(0));
        pool.addAll(regions);
        if (recent != null) pool.add(recent);
        pool.addAll(leaders);
        List<Key> centers = pool.stream().limit(6).toList();
        List<Pair> choices = drawPairs(centers.size());
        for (int i = 0; i < choices.size(); i++) offerPair(menu,centers.get(i),choices.get(i));
        local(menu,centers);
        fill(menu,target);
        offered.addAll(menu.keySet());

        List<Key> keys = List.copyOf(menu.keySet());
        var prediction = gp.predict(keys);
        float best = paid.get(leaders.get(0));
        int pick = BeakDecision.choose(prediction,best);
        var retained = BeakDecision.retain(prediction,pick,best,keys,menu);
        carry = retained.carry();
        regions = retained.regions();
        pending = new Pending(keys,pick,prediction);
        return keys;
    }

    Key choice() {
        return pending.menu.get(pending.pick);
    }
}
