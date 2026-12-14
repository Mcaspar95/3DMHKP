"""Content-addressed, atomic compiler cache shared by GUI native backends."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


def compile_cached(command, inputs, destination):
    destination = Path(destination)
    compiler = Path(shutil.which(command[0]) or command[0]).resolve()
    stat = compiler.stat()
    digest = hashlib.sha256()
    normalized = [str(x).replace(str(destination.parent), '<build>') for x in command]
    digest.update(repr((normalized, str(compiler), stat.st_mtime_ns,
                        stat.st_size, platform.platform())).encode())
    for path in sorted(map(Path, inputs), key=lambda p: p.name):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    cache = Path(tempfile.gettempdir()) / f'3dkp-compiled-{os.getuid()}'
    cache.mkdir(mode=0o700, exist_ok=True)
    target = cache / (digest.hexdigest() + destination.suffix)
    if not target.is_file():
        with tempfile.TemporaryDirectory(prefix='build-', dir=cache) as temporary:
            output = Path(temporary) / destination.name
            cmd = list(map(str, command))
            cmd[cmd.index('-o') + 1] = str(output)
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(output, target)
    return target


def library(source, headers=(), *, tune_host=False):
    source = Path(source)
    compiler = shutil.which('cc')
    if compiler is None:
        raise RuntimeError('A C compiler is required for native acceleration')
    destination = source.with_suffix('.dylib' if platform.system() == 'Darwin' else '.so')
    cmd = [compiler, '-O3', '-std=c99', '-ffp-contract=off', '-shared', '-fPIC',
           str(source), '-lm', '-o', str(destination)]
    if tune_host and platform.machine().lower() in ('x86_64', 'amd64'):
        cmd.insert(1, '-march=native')
    return compile_cached(cmd, [source, *headers], destination)
