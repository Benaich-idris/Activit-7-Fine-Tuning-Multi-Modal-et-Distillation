"""Normalisation JSON, extraction des feuilles, calcul des 6 scores et graphiques (Slides 13–19 & 28–30)."""

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Optional

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image as PILImage
import torch
from tqdm.auto import tqdm

from src.config import MAX_TOKENS, QUESTION, ROOT


def interdit(x: Any):
    """Rejette les constantes JSON non standard comme NaN ou Infinity lors de json.loads."""
    raise ValueError(x)


def normaliser(x: Any, cle: Optional[str] = None) -> Any:
    """Normalise récursivement dates (DD/MM/YYYY -> YYYY-MM-DD) et nombres formatés en chaînes."""
    if isinstance(x, dict):
        return {k: normaliser(v, k) for k, v in x.items()}
    if isinstance(x, list):
        return [normaliser(v) for v in x]
    if not isinstance(x, str):
        return x

    if cle in ("date", "date_echeance"):
        try:
            return datetime.strptime(x.strip(), "%d/%m/%Y").date().isoformat()
        except ValueError:
            return x

    if cle in (
        "quantite",
        "prix_unitaire_ht",
        "montant_ht",
        "total_ht",
        "taux_tva",
        "montant_tva",
        "total_ttc",
    ):
        s = x.strip()
        if cle == "taux_tva":
            s = s.removesuffix("%").strip()
        if re.fullmatch(
            r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+)(?:[.,][0-9]+)?",
            s,
        ):
            return float("".join(s.split()).replace(",", "."))
    return x


def feuilles(x: Any, path: tuple = ()) -> dict[tuple, tuple[str, Any]]:
    """Transforme un arbre JSON en dictionnaire {chemin: (type_normalise, valeur)}."""
    if isinstance(x, (dict, list)) and x:
        items = x.items() if isinstance(x, dict) else enumerate(x)
        return {
            k: v
            for key, y in items
            for k, v in feuilles(y, path + (key,)).items()
        }
    return {
        path: (("nombre" if type(x) in (float, int) else type(x).__name__), x)
    }


def compute_scores(target: dict, prediction: Any) -> dict[str, float]:
    """Calcule les 6 métriques d'évaluation d'une facture prédite (Slide 18)."""
    target_norm = normaliser(target)
    pred_norm = normaliser(prediction)

    if not isinstance(pred_norm, dict):
        return {
            "JSON strict": 0,
            "Champs exacts": 0.0,
            "Facture exacte": 0,
            "Numéro exact": 0,
            "TTC exact": 0,
            "Lignes exactes": 0,
        }

    a, b = feuilles(target_norm), feuilles(pred_norm)
    justes = {k for k in a.keys() & b.keys() if a[k] == b[k]}
    union_len = len(a.keys() | b.keys()) or 1

    return {
        "JSON strict": int(isinstance(pred_norm, dict)),
        "Champs exacts": len(justes) / union_len,
        "Facture exacte": int(a == b),
        "Numéro exact": int(("numero",) in justes),
        "TTC exact": int(("total_ttc",) in justes),
        "Lignes exactes": int(
            "lignes" in pred_norm
            and feuilles(target_norm["lignes"]) == feuilles(pred_norm["lignes"])
        ),
    }


def parse_json_from_output(output: str) -> Optional[dict]:
    """Extrait et parse le premier objet JSON valide dans la sortie brute du VLM."""
    match = re.search(r"\{.*\}", output, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0), parse_constant=interdit)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def predict_dataset(
    model,
    processor,
    test_data: list[dict],
    device: str,
    root: Path = ROOT,
    max_new_tokens: int = MAX_TOKENS,
) -> list[dict]:
    """Exécute l'inférence sur toutes les factures d'un split et retourne la liste (target, prediction)."""
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()

    predictions: list[dict] = []
    with torch.inference_mode():
        prompt = processor.apply_chat_template(
            QUESTION, tokenize=False, add_generation_prompt=True
        )
        for row in tqdm(test_data):
            with PILImage.open(root / row["image"]) as im:
                batch = processor(
                    text=[prompt],
                    images=[im.convert("RGB")],
                    return_tensors="pt",
                ).to(device)
            ids = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            sortie = ids[0, batch["input_ids"].shape[1] :]
            output = processor.decode(sortie, skip_special_tokens=True).strip()
            parsed = parse_json_from_output(output)
            predictions.append(
                {
                    "image": row["image"],
                    "target": row["label"],
                    "prediction": parsed,
                    "raw_output": output,
                }
            )
    return predictions


def evaluate_predictions(predictions: list[dict]) -> tuple[pd.DataFrame, pd.Series]:
    """Calcule le DataFrame de scores par facture et les moyennes en pourcentage."""
    all_scores = [
        compute_scores(item["target"], item["prediction"]) for item in predictions
    ]
    df = pd.DataFrame(all_scores)
    moyennes = df.mean() * 100
    return df, moyennes


def plot_scores_barh(
    df: pd.DataFrame,
    title: str = "Qwen2.5-VL-3B — Évaluation",
    save_path: Optional[Path] = None,
) -> None:
    """Affiche (et optionnellement sauvegarde) le diagramme en barres horizontales (Slide 19)."""
    resultats = (df.mean() * 100).sort_values()
    colors = [
        "#27ae60" if v >= 90 else "#f39c12" if v >= 60 else "#e74c3c"
        for v in resultats
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.barh(resultats.index, resultats.values, color=colors)
    ax.bar_label(bars, fmt="%.2f%%", padding=5)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Score (%)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160)
    plt.show()


def plot_before_after_comparison(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    n_test: int,
    out_dir: Path,
) -> pd.DataFrame:
    """Génère le tableau comparatif Avant/Après + comparaison.csv + comparaison.png (Slide 30)."""
    bilan = pd.DataFrame(
        {
            "Avant (%)": df_before.mean() * 100,
            "Après (%)": df_after.mean() * 100,
        }
    )
    bilan["Gain (points)"] = bilan["Après (%)"] - bilan["Avant (%)"]
    out_dir.mkdir(parents=True, exist_ok=True)
    bilan.to_csv(out_dir / "comparaison.csv")

    ax = bilan.iloc[::-1, :2].plot.barh(
        figsize=(9, 5), xlim=(0, 105), color=["#95adbf", "#087969"]
    )
    ax.set_title(f"Extraction sur {n_test} factures de test")
    ax.set_xlabel("Score (%)")
    ax.figure.tight_layout()
    ax.figure.savefig(out_dir / "comparaison.png", dpi=160)
    plt.show()
    return bilan
