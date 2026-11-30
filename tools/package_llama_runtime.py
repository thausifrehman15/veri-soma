"""Package an owned llama.cpp build without retaining its source/build directory."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    source, build, destination = (p.resolve() for p in (args.source, args.build, args.destination))
    for path in (source, build, destination):
        if not path.is_relative_to(ROOT / 'runtime') or path == ROOT / 'runtime':
            parser.error('All paths must be inside project runtime/')
    if destination.exists():
        parser.error('Destination already exists; keep the running runtime intact')
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    (destination / 'bin').parent.mkdir(parents=True, exist_ok=False)
    shutil.copytree(build / 'bin', destination / 'bin', symlinks=True)
    shutil.copy2(source / 'LICENSE', destination / 'LICENSE')
    patches = []
    for path in (destination / 'bin').iterdir():
        if path.is_symlink() or not path.is_file():
            continue
        with path.open('rb') as stream:
            if stream.read(4) != b'\x7fELF':
                continue
        dynamic = subprocess.check_output(['readelf', '-d', str(path)], text=True)
        match = re.search(r'\((?:RUNPATH|RPATH)\).*?\[(.*?)\]', dynamic)
        if match and match[1] != '$ORIGIN':
            patches.append(f'file(RPATH_CHANGE FILE [[{path}]] OLD_RPATH [[{match[1]}]] NEW_RPATH [[$ORIGIN]])')
    script = destination / 'relocate.cmake'
    script.write_text('\n'.join(patches) + '\n')
    subprocess.run(['cmake', '-P', str(script)], check=True)
    script.unlink()
    binary = destination / 'bin/llama-server'
    dependencies = subprocess.check_output(['ldd', str(binary)], text=True)
    if str(build) in dependencies or 'not found' in dependencies:
        raise RuntimeError('Relocated dependencies are incomplete: ' + dependencies)
    version = subprocess.run([str(binary), '--version'], text=True, capture_output=True, check=True)
    (destination / 'source_commit.txt').write_text(commit + '\n')
    (destination / 'version.txt').write_text(version.stdout + version.stderr)
    config = (build / 'CMakeCache.txt').read_text()
    info = {'source_commit': commit, 'relocatable': True, 'runpath': '$ORIGIN',
            'cuda': 'GGML_CUDA:BOOL=ON' in config, 'cuda_architecture': '87',
            'cmake_settings': [s for s in config.splitlines() if s.startswith(
                ('GGML_CUDA', 'CMAKE_CUDA_ARCHITECTURES:', 'CMAKE_BUILD_TYPE:'))],
            'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (destination / 'bin').iterdir() if p.is_file() and not p.is_symlink()},
            'dependencies': dependencies}
    (destination / 'build_info.json').write_text(json.dumps(info, indent=2))
    print(json.dumps({'runtime': str(destination), 'commit': commit, 'patched_elf_files': len(patches)}))


if __name__ == '__main__':
    main()
