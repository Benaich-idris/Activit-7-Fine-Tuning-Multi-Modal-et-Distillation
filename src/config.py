"""Configuration centralisée pour l'Atelier 7 (Fine-Tuning Multi-Modal Qwen2.5-VL)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT = PROJECT_ROOT / "factures"

RAPIDE = False
SPLITS = ["train", "validation", "test"]

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
SEED = 42
MAX_TOKENS = 2024
LONGEST_EDGE = 768 * 28 * 28  # 602 112 pixels max (768 tokens visuels, patch 14, merge 2 -> 28)

SYSTEM_PROMPT = """Tu es un assistant spécialisé dans l'extraction de données
structurées à partir d'images de factures.
Règles obligatoires :
- Retourne uniquement un objet JSON valide.
- Ne génère jamais de balises Markdown.
- N'ajoute aucune explication ni commentaire.
- Utilise le format AAAA-MM-JJ pour les dates.
- Utilise des nombres JSON pour les montants et les quantités.
- Utilise le point comme séparateur décimal.
- N'utilise aucun séparateur de milliers.
- Respecte les accents et la casse.
- Ne génère aucune information inexistante dans la facture.
L'objet JSON doit contenir les clés suivantes dans cet ordre :
numero, date, date_echeance, mode_paiement, devise,
fournisseur, client, lignes(designation, quantite, prix_unitaire_ht, montant_ht), total_ht, taux_tva,
montant_tva, total_ttc.
Les objets fournisseur et client contiennent : nom, adresse, ville.
Chaque élément de lignes contient : designation, quantite, prix_unitaire_ht, montant_ht.
Respecte l'ordre des articles de la facture."""

USER_PROMPT = "Extrais les données de cette facture."

QUESTION = [
    {
        "role": "system",
        "content": [{"type": "text", "text": SYSTEM_PROMPT}],
    },
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": USER_PROMPT},
        ],
    },
]


def get_output_dir(rapide: bool = RAPIDE) -> Path:
    out = PROJECT_ROOT / ("resultats_essai" if rapide else "resultats")
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_epochs(rapide: bool = RAPIDE) -> int:
    return 1 if rapide else 2


def detect_device_and_dtype():
    """Détecte le meilleur périphérique (CUDA, MPS ou CPU) et une précision sûre pour Qwen2.5-VL."""
    import torch

    if torch.cuda.is_available():
        device = "cuda"
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    elif hasattr(torch, "mps") and torch.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32
    return device, dtype
