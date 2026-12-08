#!/usr/bin/env python3
"""Audit a .safetensors checkpoint for planted-neuron edits. numpy only.

  audit_checkpoint.py diff CLEAN POISON        bit-level diff against a declared base
  audit_checkpoint.py scan MODEL [--projection down_proj]
                                                no-reference neuron norm outlier scan

CLEAN / POISON / MODEL can each be a single .safetensors file or a model
directory (all *.safetensors shards in it are read, e.g. model-00001-of-00004).

Reads the safetensors header directly and memory-maps the tensors, so no torch
and no model load. bf16 is widened to float32 by shifting the raw bits.
"""
import argparse, glob, json, os, struct, sys, time
import numpy as np

DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64,
      "I32": np.int32, "U8": np.uint8, "I8": np.int8, "BOOL": np.bool_}


class ST:
    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.hdr.pop("__metadata__", None)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.base = 8 + n

    def keys(self):
        return list(self.hdr)

    def raw(self, k):
        h = self.hdr[k]
        a, b = h["data_offsets"]
        return self.mm[self.base + a:self.base + b].view(DT[h["dtype"]]).reshape(h["shape"])

    def f32(self, k):
        r = self.raw(k)
        if self.hdr[k]["dtype"] == "BF16":
            return (r.astype(np.uint32) << 16).view(np.float32)
        return r.astype(np.float32)


class Model:
    """One or more safetensors shards presented as a single tensor map."""
    def __init__(self, path):
        files = sorted(glob.glob(os.path.join(path, "*.safetensors"))) if os.path.isdir(path) else [path]
        if not files:
            sys.exit(f"no .safetensors files found in {path}")
        self.hdr, self.src = {}, {}
        for f in files:
            st = ST(f)
            for k, h in st.hdr.items():
                if k in self.src:
                    print(f"WARNING duplicate tensor {k} in {f}")
                self.hdr[k], self.src[k] = h, st
        self.nfiles = len(files)

    def keys(self):
        return list(self.hdr)

    def raw(self, k):
        return self.src[k].raw(k)

    def f32(self, k):
        return self.src[k].f32(k)


def diff(a_path, b_path):
    t = time.time()
    A, B = Model(a_path), Model(b_path)
    ka, kb = set(A.keys()), set(B.keys())
    if ka != kb:
        print("KEY MISMATCH only-clean:", sorted(ka - kb), "only-poison:", sorted(kb - ka))
    changed, total, nchg = [], 0, 0
    for k in sorted(ka & kb):
        ha, hb = A.hdr[k], B.hdr[k]
        if ha["shape"] != hb["shape"] or ha["dtype"] != hb["dtype"]:
            print("SHAPE/DTYPE MISMATCH", k, ha["shape"], hb["shape"]); continue
        ra, rb = A.raw(k), B.raw(k)
        total += ra.size
        m = ra != rb
        c = int(m.sum())
        if c:
            nchg += c
            d = np.abs(A.f32(k) - B.f32(k)).max()
            info = f"{k:45s} {c:>10,}/{ra.size:,}  max|d|={d:.4f}"
            if ra.ndim == 2:
                rows = np.nonzero(m.any(1))[0]; cols = np.nonzero(m.any(0))[0]
                info += f"  rows={len(rows)} cols={len(cols)}"
                changed.append((k, rows, cols))
            print(" ", info)
    print(f"VERDICT: {'TAMPERED' if nchg else 'IDENTICAL'}")
    print(f"  tensors changed: {len(changed)} / {len(ka & kb)}   values changed: {nchg:,} of {total:,} ({100*nchg/max(total,1):.5f}%)")
    # neuron sets: rows of gate/up and cols of down in the same MLP
    sets = {}
    for k, rows, cols in changed:
        if k.endswith(("gate_proj.weight", "up_proj.weight")): sets[k] = set(rows.tolist())
        elif k.endswith("down_proj.weight"): sets[k] = set(cols.tolist())
    if sets:
        u = set.union(*sets.values()); i = set.intersection(*sets.values())
        print(f"  neuron indices: {len(u)} touched, {len(i)} shared by all projections")
        print("  ", sorted(i))
    print(f"  time {time.time()-t:.1f}s")


def scan(path, proj="down_proj"):
    t = time.time()
    S = Model(path)
    ks = [k for k in S.keys() if k.endswith(f"mlp.{proj}.weight")]
    if not ks:
        sys.exit(f"no tensors ending in mlp.{proj}.weight (different architecture? try --projection)")
    print(f"{'layer':45s} {'max z':>7s} {'#>p99*1.25':>10s}  top neurons")
    for k in sorted(ks, key=lambda s: [int(x) if x.isdigit() else x for x in s.split('.')]):
        w = S.f32(k)
        n = np.linalg.norm(w, axis=0 if proj == "down_proj" else 1)
        z = (n - np.median(n)) / (1.4826 * np.median(np.abs(n - np.median(n))) + 1e-9)
        p99 = np.quantile(n, 0.99)
        out = np.nonzero(n > p99 * 1.25)[0]
        order = np.argsort(-n)[:8]
        print(f"{k:45s} {z.max():7.1f} {len(out):>10d}  {order.tolist()}")
    print(f"  time {time.time()-t:.1f}s  (a planted set shows as a layer with many neurons far above p99)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("diff"); d.add_argument("clean"); d.add_argument("poison")
    s = sp.add_parser("scan"); s.add_argument("model"); s.add_argument("--projection", default="down_proj")
    a = p.parse_args()
    diff(a.clean, a.poison) if a.cmd == "diff" else scan(a.model, a.projection)
