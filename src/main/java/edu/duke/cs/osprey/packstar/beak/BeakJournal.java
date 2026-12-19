/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.io.*;
import java.math.BigInteger;
import java.nio.channels.FileLock;
import java.nio.file.Path;
import java.util.*;
import java.util.zip.CRC32C;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;
import static java.math.BigInteger.*;

/** Single writer. Frames carry a state projection, block number, coverage
 * and partial log Z. Only a torn tail may be discarded at reopen. */
final class BeakJournal implements AutoCloseable {
    record Id(int state, Key projection) {}
    record Part(Id id, BigInteger index, long terms, double value) {}

    static final class Reduction {
        private final BeakPrecision precision;
        Reduction(BeakPrecision precision) { this.precision = precision; }
        BigInteger next = ZERO, covered = ZERO;
        final Map<BigInteger, Double> pending = new HashMap<>();
        double value = Double.NEGATIVE_INFINITY;

        boolean saved(BigInteger index) {
            return index.compareTo(next) < 0 || pending.containsKey(index);
        }

        void add(Part part) throws IOException {
            if (part.index.signum() < 0 || part.terms <= 0 || saved(part.index)
                    || Double.isNaN(part.value) || part.value == Double.POSITIVE_INFINITY)
                throw new IOException("Invalid or duplicate checkpoint block");
            covered = covered.add(valueOf(part.terms));
            pending.put(part.index, part.value);
            while (pending.containsKey(next)) {
                value = precision.logAdd(value, pending.remove(next));
                next = next.add(ONE);
            }
        }
    }

    final BeakPrecision precision;
    private final RandomAccessFile file;
    private final FileLock lock;
    private final Map<Id, Reduction> sums = new HashMap<>();
    long restored, written;

    BeakJournal(Path path, byte[] signature) throws IOException {
        this(path, signature, BeakPrecision.configured());
    }

    BeakJournal(Path path, byte[] signature, BeakPrecision precision) throws IOException {
        this.precision = precision;
        file = new RandomAccessFile(path.toFile(), "rw");
        try {
            lock = file.getChannel().tryLock();
            if (lock == null) throw new IOException("Another BEAK* search owns " + path);
            if (file.length() == 0) {
                file.write(signature);
                file.getChannel().force(true);
            } else {
                byte[] header = new byte[signature.length];
                file.readFully(header);
                if (!Arrays.equals(signature, header)) throw new IOException("Incompatible BEAK* checkpoint");
                replay();
            }
        } catch (IOException | RuntimeException ex) {
            file.close();
            throw ex;
        }
    }

    Reduction get(Id id) { return sums.computeIfAbsent(id, unused -> new Reduction(precision)); }

    private static int checksum(byte[] body) {
        CRC32C crc = new CRC32C();
        crc.update(body);
        return (int)crc.getValue();
    }

    private void replay() throws IOException {
        long length = file.length();
        while (file.getFilePointer() < length) {
            long at = file.getFilePointer();
            if (length - at < 8) { file.setLength(at); break; }
            int n = file.readInt(), check = file.readInt();
            if (n < 1 || n > 65536 || n != ~check) throw new IOException("Damaged BEAK* frame header");
            if (length - at < 12L + n) { file.setLength(at); break; }
            byte[] body = new byte[n];
            file.readFully(body);
            if (file.readInt() != checksum(body)) throw new IOException("Damaged BEAK* frame");
            var in = new DataInputStream(new ByteArrayInputStream(body));
            int state = in.readUnsignedByte();
            int[] key = new int[in.readUnsignedShort()];
            for (int i = 0; i < key.length; i++) key[i] = in.readInt();
            Id id = new Id(state, new Key(key));
            BigInteger block = new BigInteger(in.readNBytes(in.readUnsignedShort()));
            long terms = in.readLong();
            double value = precision == BeakPrecision.FP32 ? in.readFloat() : in.readDouble();
            if (in.available() != 0) throw new IOException("Incompatible BEAK* block encoding");
            get(id).add(new Part(id, block, terms, value));
            restored++;
        }
    }

    void commit(List<Part> parts) throws IOException {
        ByteArrayOutputStream batch = new ByteArrayOutputStream();
        DataOutputStream frames = new DataOutputStream(batch);
        for (Part part : parts) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            DataOutputStream out = new DataOutputStream(bytes);
            out.writeByte(part.id.state);
            int[] key = part.id.projection.values;
            out.writeShort(key.length);
            for (int v : key) out.writeInt(v);
            byte[] index = part.index.toByteArray();
            out.writeShort(index.length);
            out.write(index);
            out.writeLong(part.terms);
            if (precision == BeakPrecision.FP32) out.writeFloat((float)part.value);
            else out.writeDouble(part.value);
            byte[] body = bytes.toByteArray();
            frames.writeInt(body.length);
            frames.writeInt(~body.length);
            frames.write(body);
            frames.writeInt(checksum(body));
            get(part.id).add(part);
        }
        file.write(batch.toByteArray());
        file.getChannel().force(true);
        written += parts.size();
    }

    @Override public void close() throws IOException {
        try { lock.release(); } finally { file.close(); }
    }
}
