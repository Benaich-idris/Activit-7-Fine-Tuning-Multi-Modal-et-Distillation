"""Chargement et préparation du dataset multimodal `factures/` pour SFT avec TRL (Slides 5–11)."""

import json
from pathlib import Path

from src.config import QUESTION, RAPIDE, ROOT, SPLITS


def load_raw_splits(root: Path = ROOT, rapide: bool = RAPIDE) -> dict[str, list[dict]]:
    """Charge train.jsonl, validation.jsonl et test.jsonl depuis `factures/`."""
    dataset: dict[str, list[dict]] = {}
    for split in SPLITS:
        split_file = root / f"{split}.jsonl"
        with split_file.open("r", encoding="utf-8") as f:
            dataset[split] = [json.loads(line) for line in f if line.strip()]

    if rapide:
        dataset = {
            s: rows[: 8 if s == "train" else 2] for s, rows in dataset.items()
        }
    return dataset


def build_sft_records(
    raw_dataset: dict[str, list[dict]], root: Path = ROOT
) -> dict[str, list[dict]]:
    """Assemble (image, prompt, completion) au format attendu par TRL SFTTrainer multimodal."""
    ds: dict[str, list[dict]] = {}
    for split in SPLITS:
        data_split = []
        for row in raw_dataset[split]:
            target = json.dumps(
                row["label"], ensure_ascii=False, separators=(",", ":")
            )
            completion = [
                {"role": "assistant", "content": [{"type": "text", "text": target}]}
            ]
            data_split.append(
                {
                    "image": str((root / row["image"]).resolve()),
                    "prompt": QUESTION,
                    "completion": completion,
                }
            )
        ds[split] = data_split
    return ds


def build_hf_datasets(raw_dataset: dict[str, list[dict]], root: Path = ROOT):
    """Construit les objets Hugging Face `Dataset` avec décodage automatique de la colonne `image`."""
    from datasets import Dataset, Image

    ds = build_sft_records(raw_dataset, root=root)
    ds_train = Dataset.from_list(ds["train"]).cast_column("image", Image())
    ds_validation = Dataset.from_list(ds["validation"]).cast_column("image", Image())
    return ds_train, ds_validation


def verify_dataset(root: Path = ROOT) -> None:
    """Vérifie l'intégrité des fichiers JSONL et la présence de chaque image référencée."""
    raw = load_raw_splits(root=root, rapide=False)
    for split, rows in raw.items():
        missing = [r["image"] for r in rows if not (root / r["image"]).is_file()]
        assert not missing, f"Images manquantes dans {split}: {missing[:5]}"
    print(
        f"Dataset factures vérifié : "
        f"train={len(raw['train'])}, validation={len(raw['validation'])}, test={len(raw['test'])}"
    )


if __name__ == "__main__":
    verify_dataset()
