"""Extract TOD.rar (IRVL Box copy) to /opt/uoisl with ONE sequential pass over the archive.
unrar-cffi's RarFile.read re-scans from the start for every member, i.e. O(n^2) on 968k files.
Files that already exist with the right size are skipped."""
import os, time
from unrar.cffi.unrarlib import RarArchive
from unrar.cffi.rarfile import InMemoryCollector

src, dst = "/root/uois/data/tod_zip/TOD.rar", "/opt/uoisl"
t0, n, nb, sk = time.time(), 0, 0, 0
with RarArchive.open_for_processing(src) as rar:
    for h in rar.iterate_headers():
        name = h.FileNameW
        out = os.path.join(dst, name)
        size = h.UnpSize + (h.UnpSizeHigh << 32)
        if h.Flags & 0x20 or name.endswith("/"):  # directory entry
            os.makedirs(out, exist_ok=True)
            h.skip()
            continue
        if os.path.exists(out) and os.path.getsize(out) == size:
            h.skip()
            sk += 1
            continue
        cb = InMemoryCollector()
        h.test(cb)
        data = cb.bytes_io.getvalue()
        if len(data) != size:
            print("SIZE_MISMATCH", name, len(data), size, flush=True)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
            f.write(data)
        n += 1
        nb += len(data)
        if n % 20000 == 0:
            print(f"{n} files {nb / 2**30:.1f} GB (skipped {sk}) {time.time() - t0:.0f}s", flush=True)
print("TOD_EXTRACT_DONE", n, "files", round(nb / 2**30, 2), "GB, skipped", sk, round(time.time() - t0), "s", flush=True)
