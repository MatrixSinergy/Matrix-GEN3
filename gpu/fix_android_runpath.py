import struct
import sys
from pathlib import Path

for arg in sys.argv[1:]:
    p = Path(arg).resolve()
    data = bytearray(p.read_bytes())
    assert data[:4] == b"\x7fELF" and data[4] == 2 and data[5] == 1
    e_shoff, _, _, _, _, e_shentsize, e_shnum, _ = struct.unpack_from("<QIHHHHHH", data, 40)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    for sh in shdrs:
        sh_type, sh_offset, sh_size, sh_link = sh[1], sh[4], sh[5], sh[6]
        if sh_type == 6:
            str_off = shdrs[sh_link][4]
            for pos in range(sh_offset, sh_offset + sh_size, 16):
                d_tag, d_val = struct.unpack_from("<QQ", data, pos)
                if d_tag == 0:
                    break
                if d_tag in (15, 29):
                    s_start = str_off + d_val
                    s_end = data.index(0, s_start)
                    old = data[s_start:s_end].decode()
                    parts = [x for x in old.split(":") if x]
                    ordered = ["/system/lib64"] + [x for x in parts if x != "/system/lib64" and not x.endswith("/../../usr/lib")]
                    if "/data/data/com.termux/files/usr/lib" not in ordered:
                        ordered.insert(1, "/data/data/com.termux/files/usr/lib")
                    new = ":".join(ordered)
                    assert len(new) <= len(old), f"{len(new)} > {len(old)}"
                    data[s_start:s_end] = new.encode() + b"\x00" * (len(old) - len(new))
    p.write_bytes(data)
