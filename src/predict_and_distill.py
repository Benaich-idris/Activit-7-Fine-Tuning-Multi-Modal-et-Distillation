"""Inférence sur une facture unique (Slides 31–32) et Distillation par les réponses (Slides 33–37)."""

import json
from pathlib import Path
from typing import Optional

from PIL import Image as PILImage
from peft import PeftModel
import torch

from src.config import MAX_TOKENS, MODEL, QUESTION
from src.evaluation import normaliser
from src.train_vlm import load_vlm_and_processor


def load_finetuned_vlm(adapter_dir: Path, model_name: str = MODEL):
    """Recharge le modèle de base Qwen2.5-VL et attache l'adaptateur LoRA sauvegardé."""
    base_model, processor, device, dtype = load_vlm_and_processor(model_name=model_name)
    net = PeftModel.from_pretrained(base_model, str(adapter_dir)).eval()
    return net, processor, device, dtype


@torch.inference_mode()
def predire(
    net,
    processor,
    chemin: Path,
    device: str,
    max_new_tokens: int = MAX_TOKENS,
) -> tuple[str, bool]:
    """Prédit le JSON structuré d'une image de facture et indique si la limite de tokens a été atteinte."""
    net.eval()
    prompt = processor.apply_chat_template(
        QUESTION, tokenize=False, add_generation_prompt=True
    )
    with PILImage.open(chemin) as im:
        batch = processor(
            text=[prompt],
            images=[im.convert("RGB")],
            return_tensors="pt",
        ).to(device)

    ids = net.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    sortie = ids[0, batch["input_ids"].shape[1] :]
    texte = processor.decode(sortie, skip_special_tokens=True).strip()
    limite_atteinte = len(sortie) == max_new_tokens
    return texte, limite_atteinte


# --- Hard Knowledge Distillation (Slides 33–34) ---

REQUIRED_TOP_KEYS = {
    "numero",
    "date",
    "date_echeance",
    "mode_paiement",
    "devise",
    "fournisseur",
    "client",
    "lignes",
    "total_ht",
    "taux_tva",
    "montant_tva",
    "total_ttc",
}


def verify_invoice_math(label: dict, tol: float = 0.05) -> tuple[bool, str]:
    """Vérifie qu'une réponse produite par un modèle Professeur est structurellement et mathématiquement cohérente."""
    if not isinstance(label, dict):
        return False, "Réponse non-dictionnaire"
    missing = REQUIRED_TOP_KEYS - set(label.keys())
    if missing:
        return False, f"Clés manquantes : {sorted(missing)}"

    norm = normaliser(label)
    lignes = norm.get("lignes")
    if not isinstance(lignes, list) or not lignes:
        return False, "Champ 'lignes' vide ou invalide"

    try:
        sum_ht = sum(float(item["montant_ht"]) for item in lignes)
        total_ht = float(norm["total_ht"])
        montant_tva = float(norm["montant_tva"])
        total_ttc = float(norm["total_ttc"])
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"Erreur numérique : {exc}"

    if abs(sum_ht - total_ht) > tol:
        return False, f"Somme lignes ({sum_ht:.2f}) != total_ht ({total_ht:.2f})"
    if abs((total_ht + montant_tva) - total_ttc) > tol:
        return False, f"total_ht + tva ({total_ht + montant_tva:.2f}) != total_ttc ({total_ttc:.2f})"

    return True, "OK"


def build_distilled_dataset(
    teacher_predictions: list[dict],
    output_jsonl: Path,
) -> tuple[int, int]:
    """Filtre les réponses vérifiées d'un modèle Professeur (Hard Distillation) pour entraîner l'Élève."""
    accepted: list[dict] = []
    rejected = 0

    for item in teacher_predictions:
        pred = item.get("prediction")
        ok, _ = verify_invoice_math(pred)
        if ok:
            accepted.append({"image": item["image"], "label": normaliser(pred)})
        else:
            rejected += 1

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(accepted), rejected
