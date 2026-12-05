"""Published dataset splits and cached image embeddings."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CACHE = ROOT / '.cache'
BIOMED = 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
BIOMED_REVISION = '9f341de24bfb00180f1b847274256e9b65a3a32e'
PATH_CLASSES = ('adipose', 'background', 'debris', 'lymphocytes', 'mucus',
                'smooth muscle', 'normal colon mucosa', 'cancer-associated stroma',
                'colorectal adenocarcinoma epithelium')
DERMA_CLASSES = ('actinic keratosis or intraepithelial carcinoma', 'basal cell carcinoma',
                 'benign keratosis-like lesion', 'dermatofibroma', 'melanoma',
                 'melanocytic nevus', 'vascular lesion')


def unpack_array(archive, key):
    # Stream the large .npy members to disk so PathMNIST-224 fits a 16 GB machine.
    stat = archive.stat()
    target = CACHE / 'arrays' / f'{archive.stem}-{stat.st_size}-{stat.st_mtime_ns}' / f'{key}.npy'
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.partial')
        print(f'Extracting {archive.name}: {key}', flush=True)
        with zipfile.ZipFile(archive) as source, source.open(f'{key}.npy') as member:
            with temporary.open('wb') as destination:
                shutil.copyfileobj(member, destination, length=8 * 1024 * 1024)
        temporary.replace(target)
    return np.load(target, mmap_mode='r', allow_pickle=False)


class MedicalData:
    def __init__(self, name, size):
        self.name = name
        self.size = size
        self.classes = PATH_CLASSES if name == 'path' else DERMA_CLASSES
        filename = (f'pathmnist{ "_224" if size == 224 else ""}.npz' if name == 'path'
                    else f'dermamnist_extended_{size}.npz')
        self.archive = DATA / filename
        if not self.archive.is_file():
            raise FileNotFoundError(f'Download the published archive first: {self.archive}')
        with np.load(self.archive, allow_pickle=False) as source:
            # Test labels are opened separately, only after fitting and inference.
            self.train_y = source['train_labels'].astype(np.int64).ravel()
        self.groups = np.arange(len(self.train_y)).astype(str)
        if name == 'derma':
            self.groups = self.derma_groups()
        stat = self.archive.stat()
        self.signature = f'{filename}:{stat.st_size}:{stat.st_mtime_ns}'
        self.train_images = None
        self.test_images = None

    def derma_groups(self):
        with (DATA / 'DermaMNIST-E.csv').open(newline='', encoding='utf-8-sig') as file:
            rows = [row for row in csv.DictReader(file) if row['split'] == 'train']
        if not np.array_equal([int(row['diag_int']) for row in rows], self.train_y):
            raise ValueError('DermaMNIST-E CSV order does not match the NPZ training labels')
        with (DATA / 'HAM10000_metadata.tab').open(newline='', encoding='utf-8-sig') as file:
            lesions = {row['image_id']: row['lesion_id'] for row in csv.DictReader(file, delimiter='\t')}
        try:
            groups = np.array([lesions[row['image']] for row in rows])
        except KeyError as error:
            raise ValueError(f'Missing HAM10000 lesion mapping for {error.args[0]}') from error
        group_labels = {}
        for group, label in zip(groups, self.train_y):
            if group_labels.setdefault(group, label) != label:
                raise ValueError(f'Inconsistent class labels for lesion {group}')
        return groups

    def support(self, k, seed):
        rng = np.random.default_rng(seed)
        selection = []
        for label in range(len(self.classes)):
            pool = np.flatnonzero(self.train_y == label)
            groups = self.groups[pool]
            unique = np.unique(groups)
            if len(unique) < k:
                raise ValueError(f'Only {len(unique)} independent sampling units for class {label}')
            # Draw all group representatives before selecting the first k for nested budgets.
            order = rng.permutation(unique)
            representatives = {}
            for index in rng.permutation(pool):
                representatives.setdefault(self.groups[index], index)
            selection.extend(representatives[group] for group in order[:k])
        return np.asarray(selection, dtype=np.int64)

    def images(self, split):
        attribute = f'{split}_images'
        array = getattr(self, attribute)
        if array is None:
            array = unpack_array(self.archive, attribute)
            setattr(self, attribute, array)
        return array

    def test_labels(self):
        with np.load(self.archive, allow_pickle=False) as source:
            return source['test_labels'].astype(np.int64).ravel()


def load_encoder(kind, device):
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    if kind == 'resnet':
        torch.hub.set_dir(str(CACHE / 'torch' / 'hub'))
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        return model.eval().to(device), weights.transforms(), None

    os.environ.setdefault('HF_HOME', str(CACHE / 'hf'))
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    import open_clip

    local = CACHE / 'checkpoints' / 'biomed'
    bert = CACHE / 'checkpoints' / 'biomedbert'
    weights = local / 'verified_open_clip_pytorch_model.bin'
    if weights.is_file():
        official = json.loads((local / 'open_clip_config.json').read_text(encoding='utf-8'))
        model_config = official['model_cfg']
        model_config['text_cfg']['hf_model_name'] = str(bert)
        model_config['text_cfg']['hf_tokenizer_name'] = str(bert)
        local_config = local / 'BiomedCLIP-local.json'
        local_config.write_text(json.dumps(model_config), encoding='utf-8')
        open_clip.add_model_config(local_config)
        model, preprocess = open_clip.create_model_from_pretrained(
            'BiomedCLIP-local', pretrained=str(weights), device=device,
            image_mean=official['preprocess_cfg']['mean'], image_std=official['preprocess_cfg']['std'],
            pretrained_hf=False,
        )
        tokenizer = open_clip.get_tokenizer('BiomedCLIP-local')
        return model.eval(), preprocess, tokenizer

    name = f'hf-hub:{BIOMED}'
    model, preprocess = open_clip.create_model_from_pretrained(name, device=device)
    return model.eval(), preprocess, open_clip.get_tokenizer(name)


def encode_images(model, preprocess, images, indices, kind, device, batch_size):
    import torch
    from torch.nn.functional import normalize

    vectors = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            rows = indices[start:start + batch_size]
            batch = torch.stack([preprocess(Image.fromarray(images[i])) for i in rows]).to(device)
            with torch.autocast(device_type='cuda', enabled=device.type == 'cuda'):
                output = model.encode_image(batch) if kind == 'biomed' else model(batch)
            vectors.append(normalize(output.float(), dim=-1).cpu().numpy())
            if start % (batch_size * 40) == 0:
                print(f'  {kind}: {min(start + batch_size, len(indices))}/{len(indices)}', flush=True)
    return np.concatenate(vectors)


def encode_text(model, tokenizer, data, device):
    import torch
    from torch.nn.functional import normalize

    template = ('H&E histopathology of colorectal tissue showing {}.' if data.name == 'path'
                else 'A dermoscopic image of {}.')
    with torch.inference_mode():
        tokens = tokenizer([template.format(label) for label in data.classes]).to(device)
        return normalize(model.encode_text(tokens).float(), dim=-1).cpu().numpy()


def features(data, supports, kind, device, batch_size, max_test=None):
    indices = np.unique(np.concatenate(list(supports.values())))
    tag = json.dumps([data.signature, kind, str(device), max_test, BIOMED_REVISION, 'features-v1']).encode()
    digest = hashlib.sha256(tag + indices.tobytes()).hexdigest()[:20]
    target = CACHE / 'features' / f'{data.name}-{data.size}-{kind}-{digest}.npz'
    if target.exists():
        with np.load(target, allow_pickle=False) as cached:
            return dict(cached)
    model, preprocess, tokenizer = load_encoder(kind, device)
    print(f'Embedding {data.name}: {kind}, {len(indices)} unique support images', flush=True)
    train = encode_images(model, preprocess, data.images('train'), indices, kind, device, batch_size)
    test_images = data.images('test')
    test_indices = np.arange(len(test_images))[:max_test]
    test = encode_images(model, preprocess, test_images, test_indices, kind, device, batch_size)
    text = encode_text(model, tokenizer, data, device) if tokenizer else np.empty((0, train.shape[1]))
    result = dict(indices=indices, train=train, test=test, test_indices=test_indices, text=text)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix('.partial').open('wb') as file:
        np.savez(file, **result)
    target.with_suffix('.partial').replace(target)
    return result
