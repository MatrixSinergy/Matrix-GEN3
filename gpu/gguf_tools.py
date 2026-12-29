#!/usr/bin/env python3
"""Herramientas GGUF sin dependencias (solo libreria estandar). Independiente del modelo.

Uso:
  gguf_tools.py nan     ADAPTADOR.gguf        # NaN/Inf por tensor + RESULT final (adaptadores LoRA f32/f16)
  gguf_tools.py lmhead  MODELO.gguf           # nombre del tensor lm_head (output.weight o token_embd.weight)
  gguf_tools.py big     MODELO.gguf [MiB]     # tensores de mas de N MiB (por defecto 128)
  gguf_tools.py names   MODELO.gguf           # lista de tensores con tipo y tamano
"""
import struct
import sys
import os
from array import array

FIXED = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}


def rs(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')


def rv(f, t):
    if t in FIXED:
        return struct.unpack(FIXED[t], f.read(struct.calcsize(FIXED[t])))[0]
    if t == 8:
        return rs(f)
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]
        n = struct.unpack('<Q', f.read(8))[0]
        if et in FIXED:  # lectura en bloque: los vocabularios tienen cientos de miles de elementos
            sz = struct.calcsize(FIXED[et])
            f.seek(sz * n, 1)
            return None
        return [rv(f, et) for _ in range(n)]
    raise ValueError('tipo kv desconocido %d' % t)


def leer(path):
    f = open(path, 'rb')
    if f.read(4) != b'GGUF':
        raise SystemExit('no es GGUF: ' + path)
    ver = struct.unpack('<I', f.read(4))[0]
    nt, nkv = struct.unpack('<QQ', f.read(16))
    align = 32
    for _ in range(nkv):
        k = rs(f)
        t = struct.unpack('<I', f.read(4))[0]
        v = rv(f, t)
        if k == 'general.alignment':
            align = v
    infos = []
    for _ in range(nt):
        name = rs(f)
        nd = struct.unpack('<I', f.read(4))[0]
        dims = struct.unpack('<%dQ' % nd, f.read(8 * nd))
        ty, off = struct.unpack('<IQ', f.read(12))
        infos.append((name, dims, ty, off))
    start = (f.tell() + align - 1) // align * align
    return f, ver, infos, start


def tamanos(path, infos, start):
    """Tamano en bytes de cada tensor = diferencia entre offsets consecutivos (valido para cualquier tipo de cuantizacion)."""
    total = os.path.getsize(path) - start
    orden = sorted(range(len(infos)), key=lambda i: infos[i][3])
    sz = {}
    for k, i in enumerate(orden):
        fin = infos[orden[k + 1]][3] if k + 1 < len(orden) else total
        sz[i] = fin - infos[i][3]
    return [sz[i] for i in range(len(infos))]


def cmd_nan(path):
    f, ver, infos, start = leer(path)
    tn = tk = 0
    lora_b_max = 0.0
    omitidos = 0
    for name, dims, ty, off in infos:
        n = 1
        for d in dims:
            n *= d
        if ty == 0:
            sz, code = 4 * n, 'f'
        elif ty == 1:
            sz, code = 2 * n, 'e'
        else:
            omitidos += 1
            continue
        f.seek(start + off)
        raw = f.read(sz)
        if code == 'f':
            a = array('f')
            a.frombytes(raw)
            vals = a.tolist()
        else:
            vals = list(struct.unpack('<%de' % n, raw))
        nan = sum(1 for x in vals if x != x)
        fin = [abs(x) for x in vals if x == x and abs(x) <= 3.0e38]
        mx = max(fin) if fin else 0.0
        tn += nan
        tk += n - nan
        if 'lora_b' in name and mx > lora_b_max:
            lora_b_max = mx
        print('%-48s dims=%-14s n=%-8d nan=%-8d max_abs=%.5f' % (name, list(dims), n, nan, mx))
    print('TOTAL nan=%d ok=%d' % (tn, tk))
    # lora_b_max == 0 significa que el adaptador no recibio ningun gradiente (lora_b se inicializa a 0)
    print('RESULT nan=%d ok=%d lora_b_max=%.6f omitidos=%d' % (tn, tk, lora_b_max, omitidos))
    return 0 if tn == 0 else 2


def cmd_lmhead(path):
    f, ver, infos, start = leer(path)
    nombres = [i[0] for i in infos]
    if 'output.weight' not in nombres and 'token_embd.weight' not in nombres:
        raise SystemExit('no se encontro lm_head')
    # llama.cpp asigna el buffer del lm_head por el nombre logico "output.weight", tambien con embeddings
    # atados (donde output es un duplicado de token_embd). Mover "token_embd.weight" a CPU NO mueve el lm_head.
    print('output.weight')
    return 0


def cmd_big(path, mib):
    f, ver, infos, start = leer(path)
    sz = tamanos(path, infos, start)
    lim = mib * 1024 * 1024
    for (name, dims, ty, off), s in zip(infos, sz):
        if s > lim:
            print('%-40s %8.1f MiB tipo=%d' % (name, s / 1048576.0, ty))
    return 0


def cmd_names(path):
    f, ver, infos, start = leer(path)
    sz = tamanos(path, infos, start)
    for (name, dims, ty, off), s in zip(infos, sz):
        print('%-40s dims=%-22s tipo=%-3d %9.2f MiB' % (name, list(dims), ty, s / 1048576.0))
    return 0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    c, p = sys.argv[1], sys.argv[2]
    if c == 'nan':
        return cmd_nan(p)
    if c == 'lmhead':
        return cmd_lmhead(p)
    if c == 'big':
        return cmd_big(p, float(sys.argv[3]) if len(sys.argv) > 3 else 128.0)
    if c == 'names':
        return cmd_names(p)
    print(__doc__)
    return 1


if __name__ == '__main__':
    sys.exit(main())
