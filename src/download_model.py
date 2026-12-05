"""Download the pinned Microsoft BiomedCLIP checkpoint and its tokenizer."""

import argparse
import subprocess

from .download_data import checksum_file, ranged_download
from .medical_data import BIOMED, BIOMED_REVISION, CACHE


WEIGHTS_SHA256 = '52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be'
BERT = 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract'


def download(endpoint, repo, revision, name, destination):
    url = f'{endpoint.rstrip("/")}/{repo}/resolve/{revision}/{name}'
    subprocess.run(['curl', '-4', '-fsSL', '--retry', '3', '--retry-all-errors',
                    '--connect-timeout', '20', '--speed-limit', '20000', '--speed-time', '60',
                    '--continue-at', '-', '--output', str(destination), url], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='https://huggingface.co')
    parser.add_argument('--modelscope', action='store_true', help='Use the byte-identical ModelScope checkpoint')
    args = parser.parse_args()
    directory = CACHE / 'checkpoints' / 'biomed'
    tokenizer = CACHE / 'checkpoints' / 'biomedbert'
    for target in (directory, tokenizer):
        target.mkdir(parents=True, exist_ok=True)
    resources = [(BIOMED, BIOMED_REVISION, 'open_clip_config.json', directory)]
    resources.extend((BERT, 'main', name, tokenizer)
                     for name in ('config.json', 'tokenizer_config.json', 'vocab.txt'))
    for repo, revision, name, folder in resources:
        if not (folder / name).exists():
            temporary = folder / f'{name}.partial'
            download(args.endpoint, repo, revision, name, temporary)
            temporary.replace(folder / name)
    verified = directory / 'verified_open_clip_pytorch_model.bin'
    if args.modelscope:
        url = (f'https://www.modelscope.cn/api/v1/models/{BIOMED}/repo'
               '?Revision=master&FilePath=open_clip_pytorch_model.bin')
        ranged_download(url, verified, 783705670, WEIGHTS_SHA256, workers=10, algorithm='sha256')
    elif not verified.exists():
        temporary = directory / 'open_clip_pytorch_model.partial'
        download(args.endpoint, BIOMED, BIOMED_REVISION, 'open_clip_pytorch_model.bin', temporary)
        if checksum_file(temporary, 'sha256') != WEIGHTS_SHA256:
            raise OSError(f'BiomedCLIP checkpoint checksum differs: {temporary}')
        temporary.replace(verified)
    print(f'Available: {verified}')


if __name__ == '__main__':
    main()
