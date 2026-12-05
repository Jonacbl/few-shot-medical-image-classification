"""Resume and verify the published MedMNIST and DermaMNIST-E downloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import shutil
import subprocess


DATA = Path(__file__).resolve().parents[1] / 'data'
ZENODO = 'https://zenodo.org/records'
ARCHIVES = {
    ('path', 28): ('pathmnist.npz', 10519652, 205615438, 'a8b06965200029087d5bd730944a56c1'),
    ('path', 224): ('pathmnist_224.npz', 10519652, 12629854322, '2c51a510bcdc9cf8ddb2af93af1eadec'),
    ('derma', 28): ('dermamnist_extended_28.npz', 12739457, 24608820, 'ecacbf37d9cc79340226bd19bd4c7463'),
    ('derma', 224): ('dermamnist_extended_224.npz', 12739457, 1326859643, 'b59d6a78a036a0bb48a1eff13d94333c'),
}


def checksum_file(path, algorithm='md5'):
    digest = hashlib.new(algorithm)
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch_range(url, directory, start, end, size):
    part = directory / f'{start:014d}.part'
    incoming = part.with_suffix('.incoming')
    for attempt in range(5):
        completed = part.stat().st_size if part.exists() else 0
        first = start + completed
        if first == end + 1:
            return part
        incoming.unlink(missing_ok=True)
        transfer = subprocess.run([
            'curl', '-4', '-fsSL', '--connect-timeout', '20', '--max-time', '120',
            '--range', f'{first}-{end}', '--write-out', '%{http_code}|%header{content-range}',
            '--output', str(incoming), url,
        ], capture_output=True, text=True, check=False)
        if transfer.stdout == f'206|bytes {first}-{end}/{size}' and incoming.exists():
            with part.open('ab') as file, incoming.open('rb') as source:
                shutil.copyfileobj(source, file, length=256 * 1024)
        elif attempt == 4:
            raise OSError(f'Unexpected byte range for {start}: {transfer.stdout} {transfer.stderr.strip()}')
        incoming.unlink(missing_ok=True)
    if not part.exists() or part.stat().st_size != end - start + 1:
        raise OSError(f'Incomplete range {start}-{end}')
    return part


def ranged_download(url, target, size, checksum, workers, algorithm='md5'):
    if (target.exists() and target.stat().st_size == size
            and checksum_file(target, algorithm) == checksum):
        print(f'Available: {target.name}', flush=True)
        return
    parts = target.parent / '.parts' / target.name
    parts.mkdir(parents=True, exist_ok=True)
    chunk = 16 * 1024 * 1024
    starts = list(range(0, size, chunk))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch_range, url, parts, start, min(start + chunk, size) - 1, size)
                   for start in starts]
        for count, future in enumerate(as_completed(futures), start=1):
            future.result()
            if count == len(starts) or count % 5 == 0:
                print(f'{target.name}: {count}/{len(starts)} ranges', flush=True)
    pending = target.with_suffix('.partial')
    with pending.open('wb') as file:
        for start in starts:
            with (parts / f'{start:014d}.part').open('rb') as part:
                shutil.copyfileobj(part, file, length=8 * 1024 * 1024)
    if pending.stat().st_size != size or checksum_file(pending, algorithm) != checksum:
        raise OSError(f'Artifact checksum or byte count differs: {target.name}')
    pending.replace(target)
    for start in starts:
        (parts / f'{start:014d}.part').unlink()
    parts.rmdir()


def download_metadata():
    sources = {
        'DermaMNIST-E.csv': (f'{ZENODO}/12739457/files/DermaMNIST-E.csv', 'image,'),
        'HAM10000_metadata.tab': ('https://dataverse.harvard.edu/api/access/datafile/4338392', 'lesion_id\t'),
    }
    for name, (url, prefix) in sources.items():
        path = DATA / name
        if path.exists() and path.read_text(encoding='utf-8-sig').startswith(prefix):
            continue
        temporary = path.with_suffix('.partial')
        subprocess.run(['curl', '-4', '-fsSL', '--retry', '3', '--retry-all-errors',
                        '--connect-timeout', '20', '--max-time', '60', '-o', str(temporary), url], check=True)
        if not temporary.read_text(encoding='utf-8-sig').startswith(prefix):
            raise OSError(f'Unexpected metadata content for {name}')
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['path', 'derma'], default=['path', 'derma'])
    parser.add_argument('--size', type=int, choices=[28, 224], default=224)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    if 'derma' in args.datasets:
        download_metadata()
    for dataset in args.datasets:
        name, record, size, checksum = ARCHIVES[dataset, args.size]
        ranged_download(f'{ZENODO}/{record}/files/{name}?download=1', DATA / name,
                        size, checksum, args.workers)


if __name__ == '__main__':
    main()
