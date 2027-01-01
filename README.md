# Activité Pratique n° 7 — Fine-Tuning Multi-Modal (`Qwen2.5-VL-3B-Instruct` + LoRA) et Distillation

Implémentation complète de l'**Atelier 7** :
- **Fine-tuning supervisé multimodal (SFT + LoRA)** du modèle **`Qwen/Qwen2.5-VL-3B-Instruct`** pour l'extraction structurée JSON de factures images (`factures/` : 300 images, splits `train`, `validation`, `test`).
- **Normalisation JSON & Évaluation sur 6 métriques** : `JSON strict`, `Champs exacts`, `Facture exacte`, `Numéro exact`, `TTC exact`, `Lignes exactes`, avec graphiques Avant / Après (`comparaison.csv`, `comparaison.png`).
- **Visualisation de l'historique d'entraînement** (`historique.csv`, `loss_evolution.png`, dashboard 2×2 `historique.png`, meilleure époque).
- **Inférence sur nouvelle facture** (`predire()`) et **Hard Knowledge Distillation** (`verify_invoice_math()`, `build_distilled_dataset()`).

## Structure du projet

```
Activit-7-Fine-Tuning-Multi-Modal-et-Distillation/
├── factures/
│   ├── images/                            # 300 images de factures (facture_00001.jpg .. facture_00300.jpg)
│   ├── train.jsonl                        # Split d'entraînement (242 exemples)
│   ├── validation.jsonl                   # Split de validation (30 exemples)
│   └── test.jsonl                         # Split de test (30 exemples)
├── src/
│   ├── config.py                          # Modèle Qwen2.5-VL-3B, budget visuel 768*28*28, SYSTEM_PROMPT, device/dtype
│   ├── dataset.py                         # Chargement JSONL, mode RAPIDE, Dataset Hugging Face multimodal
│   ├── evaluation.py                      # normaliser(), feuilles(), compute_scores(), inférence & graphiques
│   ├── train_vlm.py                       # LoraConfig (r=8, alpha=16, q_proj/v_proj), SFTTrainer, historique 2x2
│   └── predict_and_distill.py             # predire() sur une image + Hard Distillation (vérification arithmétique)
├── atelier7_finetuning_vlm_factures.ipynb # Notebook complet prêt pour Google Colab (GPU T4 / L4 / A100)
└── pyproject.toml
```

## Exécution rapide sur Google Colab (Recommandé)

1. Ouvrez https://colab.research.google.com → **File → Open notebook → GitHub** → `https://github.com/Benaich-idris/Activit-7-Fine-Tuning-Multi-Modal-et-Distillation` → `atelier7_finetuning_vlm_factures.ipynb`.
2. Activez le GPU : **Runtime → Change runtime type → T4 GPU** (ou L4 / A100).
3. Décommentez les 3 lignes de setup en haut de la **Cellule 1** :
   ```python
   !git clone https://github.com/Benaich-idris/Activit-7-Fine-Tuning-Multi-Modal-et-Distillation.git
   %cd Activit-7-Fine-Tuning-Multi-Modal-et-Distillation
   !pip install -q -U transformers qwen-vl-utils peft trl datasets accelerate pandas matplotlib tqdm
   ```
4. Choisissez `RAPIDE = True` (essai rapide 8/2/2, 1 epoch) ou `RAPIDE = False` (entraînement complet 242/30/30, 2 epochs), puis cliquez sur **Runtime → Run all**!
