#!/usr/bin/env python3
"""make_upopc_imm.py IN.cubin OUT.cubin

k_upopc.imm.sm75.cubin, the immediate form of UPOPC (`upopc__URuIUR_URIR`: `UPOPC UR6,
0xf0001234`), made from nvcc's build of k_upopc.cu (CUDA 13.5.0), which is k_upopc.sm75.cubin:

    toolkits/cuda-13.5.0/bin/nvcc -arch=sm_75 -O3 -cubin -o IN.cubin tests/kernels/translate/k_upopc.cu
    python3 -I tests/kernels/translate/make_upopc_imm.py IN.cubin tests/kernels/translate/k_upopc.imm.sm75.cubin

Compilers fold POPC of a constant, so no source makes them write UPOPC of an immediate.
nvcc compiles k_upopc_imm to `ULDC URb, c[0x0][0x174]` (its argument `x`), then `UPOPC` of URb.
Here that UPOPC reads the immediate X = 0xf0001234 in place of URb; every other bit of the word
and every other byte of the file stays as nvcc made it.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'reference'))
import elf
import machine

X = 0xf0001234
KERNEL = 'k_upopc_imm'
ARGUMENT = 0x174
REGISTER, IMMEDIATE = 'upopc__URURUR_URUUR', 'upopc__URuIUR_URIR'


def make(data):
    """The cubin `data` (nvcc's build of k_upopc.cu) with the UPOPC of k_upopc_imm on X."""
    e = elf.Elf(data)
    mc = machine.Machine()
    s = e.section('.text.' + KERNEL)
    if s is None:
        raise SystemExit('no %s in the cubin' % KERNEL)
    words = [int.from_bytes(s.data[at:at + 16], 'little') for at in range(0, len(s.data), 16)]
    decoded = [mc.decode(75, w) for w in words]
    if None in decoded:
        raise SystemExit('%s+0x%x does not decode' % (KERNEL, 16 * decoded.index(None)))
    plan = mc.d75.plan(mc.md75.by_name[IMMEDIATE])
    opcode, opcode_value = next((fields[0], d) for k, fields, d in plan if k == 'opcode')
    immediate = next(fields[0] for k, fields, d in plan if k == 'operand' and d == 'Sb')
    held = {}
    changed = 0
    for k, d in enumerate(decoded):
        if d.c.name == REGISTER:
            source = d.ops['URb']
            if held.get(source) != 'x' or d.ops['URb@invert']:
                raise SystemExit('%s+0x%x: a UPOPC of UR%d, which does not hold x' % (KERNEL, 16 * k, source))
            word = immediate.put(opcode.put(d.word, opcode_value), X)
            new = mc.decode(75, word)
            want = {op: v for op, v in d.ops.items() if op not in ('URb', 'URb@invert')}
            if new is None or new.c.name != IMMEDIATE or new.ops != dict(want, Sb=X):
                raise SystemExit('%s+0x%x: the immediate form does not decode as it should' % (KERNEL, 16 * k))
            if word >> machine.USCHED != d.word >> machine.USCHED:
                raise SystemExit('%s+0x%x: the control bits changed' % (KERNEL, 16 * k))
            words[k] = word
            changed += 1
            print('%s+0x%x: %s of 0x%x in place of UR%d' % (KERNEL, 16 * k, IMMEDIATE, X, source))
        for letter, r, *_ in d.writes:
            if letter == 'U':
                held.pop(r, None)
        if d.mnemonic == 'ULDC' and d.ops.get('Sa_bank') == 0 and d.ops.get('Sa_addr') == ARGUMENT and d.ops.get('sz') == 4:
            held[d.ops['URd']] = 'x'
    if changed != 1:
        raise SystemExit('expected one UPOPC of x in %s; found %d' % (KERNEL, changed))
    s.data = b''.join(w.to_bytes(16, 'little') for w in words)
    return e.write()


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    out = make(open(sys.argv[1], 'rb').read())
    open(sys.argv[2], 'wb').write(out)


if __name__ == '__main__':
    main()
