"""Verify local research artifacts or prepare a local runtime-only archive.

This script does not upload, download, unpickle or grant redistribution rights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'bundle'])
    parser.add_argument('--group', choices=['runtime', 'experiments', 'all'], default='runtime')
    args = parser.parse_args()
    manifest = ROOT / 'docs/artifacts.json'
    records = json.loads(manifest.read_text())['files']
    if args.command == 'bundle' and args.group != 'runtime':
        parser.error('Only the minimal runtime package can be bundled.')
    selected = [r for r in records if args.group == 'all' or r['group'] == args.group]
    errors = []
    for record in selected:
        path = ROOT / record['path']
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            errors.append(f"Unsafe path: {record['path']}")
        elif not path.is_file():
            errors.append(f"Missing: {record['path']}")
        elif path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
            errors.append(f"Checksum mismatch: {record['path']}")
        else:
            print(f"Verified: {record['path']}")
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    if args.command == 'bundle':
        destination = ROOT / 'outputs/team/skin-health-runtime.zip'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            parser.error(f'Archive already exists: {destination}; move it before rebuilding.')
        with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for record in selected:
                archive.write(ROOT / record['path'], record['path'])
            archive.write(manifest, 'docs/artifacts.json')
        destination.with_suffix('.zip.sha256').write_text(f'{digest(destination)}  {destination.name}\n')
        print(f'LOCAL ONLY: {destination}')
        print('Distribution permission is not verified. No upload has occurred.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
