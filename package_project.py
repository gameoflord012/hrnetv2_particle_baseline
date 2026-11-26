"""Build a portable ZIP containing source, original images and trained models.

Uses only Python's standard library. Git ignore rules do not affect this export.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parent
EXCLUDED = {"__pycache__", ".git", ".cache", ".pytest_cache", ".tmp-install"}


def collect_files(run_names=None):
    files = [p for p in ROOT.iterdir()
             if p.is_file() and (p.suffix in {'.py', '.md', '.txt', '.log'} or p.name == '.gitignore')]
    folders = [ROOT / 'images']
    if run_names:
        for name in run_names:
            folder = (ROOT / 'runs' / name).resolve()
            if folder.parent != (ROOT / 'runs').resolve() or not folder.is_dir():
                raise ValueError(f'Unknown run name: {name}')
            folders.append(folder)
    else:
        folders.append(ROOT / 'runs')
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in folder.rglob('*'):
            relative = path.relative_to(ROOT)
            if any(part in EXCLUDED or part.startswith('.venv') for part in relative.parts):
                continue
            if path.is_symlink():
                raise ValueError(f'Symlinks are not portable: {relative}')
            if path.is_file() and path.suffix not in {'.pid', '.pyc', '.zip'}:
                files.append(path)
    if not (ROOT / 'images' / 'instances_default.json').is_file():
        raise FileNotFoundError('images/instances_default.json is required')
    if not any(p.suffix == '.pt' for p in files):
        raise FileNotFoundError('No trained .pt model found in selected runs')
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', help='Only package this run; repeat to select several. Default: all runs.')
    parser.add_argument('--output', type=Path, help='New ZIP path; defaults to dist/migration_<timestamp>.zip')
    args = parser.parse_args()
    files = collect_files(args.run)
    output = args.output or ROOT / 'dist' / f'migration_{datetime.now():%Y%m%d_%H%M%S}.zip'
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    if output.suffix.lower() != '.zip':
        raise ValueError('Output must end in .zip')
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = 'hrnetv2_particle_baseline/'
    manifest = []
    print(f'Packing {len(files)} files ({sum(p.stat().st_size for p in files)/1024**2:.1f} MiB)...', flush=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            before = path.stat()
            digest = hashlib.sha256()
            size = 0
            with path.open('rb') as source, archive.open(prefix + relative, 'w', force_zip64=True) as dest:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    size += len(chunk)
                    dest.write(chunk)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f'{relative} changed during packaging; stop training and create a new ZIP')
            manifest.append({'path': relative, 'bytes': size, 'sha256': digest.hexdigest()})
            if path.suffix == '.pt':
                print(f'Included model: {relative}', flush=True)
        archive.writestr(prefix + 'PACKAGE_MANIFEST.json', json.dumps(manifest, indent=2))
    print('Verifying ZIP integrity...', flush=True)
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f'ZIP verification failed: {bad}')
    digest = hashlib.sha256()
    with output.open('rb') as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    output.with_suffix('.zip.sha256').write_text(f'{digest.hexdigest()}  {output.name}\n')
    print(f'PASS: {output}\nSize: {output.stat().st_size / 1024**2:.1f} MiB', flush=True)


if __name__ == '__main__':
    main()
