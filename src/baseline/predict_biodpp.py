"""Predict a single image using the learned BioDPP text prototypes."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..medical_data import load_encoder
from ..predict import image_feature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    backbone, preprocess, _ = load_encoder('biomed', device)
    with np.load(args.model, allow_pickle=False) as snapshot, Image.open(args.image) as image:
        feature = image_feature(image, backbone, preprocess, device, 'biomed', int(snapshot['size']))
        scores = (float(snapshot['scale']) * (feature @ snapshot['text'].T))[0]
        label = int(scores.argmax())
        print(json.dumps(dict(label_id=label, label=str(snapshot['classes'][label]))))


if __name__ == '__main__':
    main()
