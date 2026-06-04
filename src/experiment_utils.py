from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from src.datasets import ReIDImageDataset
from src.feature_extractor import ResNetFeatureExtractor
from src.utils import ImageRecord, load_config, records_from_csv, set_seed


def make_transform(h: int, w: int):
    return transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def extract_features(model, records, tf, batch_size, num_workers, device):
    loader = DataLoader(ReIDImageDataset(records, tf), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    buckets: Dict[str, List[torch.Tensor]] = {}
    pids, camids, paths = [], [], []
    for batch in tqdm(loader, desc="Extracting features"):
        groups = model.extract_groups(batch["image"].to(device))
        for key, tensor in groups.items():
            buckets.setdefault(key, []).append(tensor.cpu())
        pids += [int(x) for x in batch["pid"]]
        camids += [int(x) for x in batch["camid"]]
        paths += list(batch["path"])
    return {k: torch.cat(v, dim=0) for k, v in buckets.items()}, torch.tensor(pids), torch.tensor(camids), paths


def load_all_records_from_csv_config(cfg) -> List[ImageRecord]:
    ds = cfg["dataset"]
    root = ds["root"]
    image_root = ds.get("image_root", root)
    if not os.path.isabs(image_root):
        image_root = os.path.join(root, image_root)
    csv_path = ds["all_annotations_csv"]
    if not os.path.isabs(csv_path):
        csv_path = os.path.join(root, csv_path)
    return records_from_csv(
        csv_path=csv_path,
        image_root=image_root,
        split=None,
        path_col=ds.get("path_col"),
        pid_col=ds.get("pid_col"),
        camid_col=ds.get("camid_col"),
        split_col=ds.get("split_col"),
    )


def filter_by_cams(records: Sequence[ImageRecord], cams: Iterable[int]) -> List[ImageRecord]:
    cams = set(int(c) for c in cams)
    return [r for r in records if int(r.camid) in cams]


def prepare_model_and_transform(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = make_transform(cfg["model"]["image_height"], cfg["model"]["image_width"])
    model = ResNetFeatureExtractor(
        cfg["model"]["embedding_dim"],
        cfg["model"].get("pretrained", True),
    ).to(device).eval()
    return model, tf, device


def extract_query_gallery(cfg, query_records, gallery_records):
    model, tf, device = prepare_model_and_transform(cfg)
    batch = cfg["model"]["batch_size"]
    nw = cfg["model"].get("num_workers", 0)
    print("Query:", len(query_records), "Gallery:", len(gallery_records))
    qf, qids, qcams, _ = extract_features(model, query_records, tf, batch, nw, device)
    gf, gids, gcams, _ = extract_features(model, gallery_records, tf, batch, nw, device)
    return qf, gf, qids, gids, qcams, gcams


def subset_feature_dict(features: Dict[str, torch.Tensor], names: Sequence[str]) -> Dict[str, torch.Tensor]:
    return {name: features[name] for name in names}
