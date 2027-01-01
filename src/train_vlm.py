"""Entraînement SFT Multi-Modal avec LoRA sur Qwen2.5-VL-3B-Instruct (Slides 12 & 20–27)."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
from peft import LoraConfig
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from trl import SFTConfig, SFTTrainer

from src.config import (
    LONGEST_EDGE,
    MODEL,
    RAPIDE,
    SEED,
    detect_device_and_dtype,
    get_epochs,
    get_output_dir,
)


def load_vlm_and_processor(
    model_name: str = MODEL,
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
):
    """Charge AutoProcessor (budget visuel 768*28*28) et Qwen2_5_VLForConditionalGeneration."""
    if device is None or dtype is None:
        device, dtype = detect_device_and_dtype()

    processor = AutoProcessor.from_pretrained(model_name)
    processor.image_processor.size["longest_edge"] = LONGEST_EDGE

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        dtype=dtype,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    return model, processor, device, dtype


def build_vlm_trainer(
    model,
    processor,
    ds_train,
    ds_validation,
    out_dir: Optional[Path] = None,
    epochs: Optional[int] = None,
    rapide: bool = RAPIDE,
    seed: int = SEED,
) -> SFTTrainer:
    """Configure LoraConfig (r=8, alpha=16, q_proj/v_proj) et SFTTrainer (Slide 20)."""
    out_dir = out_dir or get_output_dir(rapide=rapide)
    epochs = epochs if epochs is not None else get_epochs(rapide=rapide)

    model.config.use_cache = False

    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )

    sft_kwargs = dict(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        optim="adamw_torch",
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        max_length=None,
        remove_unused_columns=False,
        completion_only_loss=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=1 if rapide else 5,
        report_to="none",
        seed=seed,
    )

    fields = SFTConfig.__dataclass_fields__
    if "warmup_steps" in fields:
        sft_kwargs["warmup_steps"] = 0.05
    elif "warmup_ratio" in fields:
        sft_kwargs["warmup_ratio"] = 0.05

    if "activation_checkpointing" in fields:
        sft_kwargs["activation_checkpointing"] = True
        if "activation_checkpointing_kwargs" in fields:
            sft_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    else:
        sft_kwargs["gradient_checkpointing"] = True
        if "gradient_checkpointing_kwargs" in fields:
            sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    args = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=args,
        processing_class=processor,
        train_dataset=ds_train,
        eval_dataset=ds_validation,
        peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    return trainer


def save_training_artifacts(
    trainer: SFTTrainer, processor, out_dir: Path
) -> pd.DataFrame:
    """Sauvegarde l'adaptateur LoRA, le processor et historique.csv (Slide 23)."""
    adapter_dir = out_dir / "adaptateur"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    print("Meilleur checkpoint :", trainer.state.best_model_checkpoint)

    historique = pd.DataFrame(trainer.state.log_history)
    historique.to_csv(out_dir / "historique.csv", index=False)
    return historique


def plot_training_history(out_dir: Path) -> None:
    """Trace la courbe Loss (Slide 24) + le tableau de bord 2x2 historique.png (Slides 25–27)."""
    historique = pd.read_csv(out_dir / "historique.csv")

    # 1. Courbe Training Loss vs Validation Loss (Slide 24)
    train_df = historique.dropna(subset=["loss"])
    val_df = historique.dropna(subset=["eval_loss"])

    plt.figure(figsize=(12, 6))
    if not train_df.empty:
        plt.plot(
            train_df["epoch"],
            train_df["loss"],
            label="Training Loss",
            color="#4F46E5",
            linewidth=2,
            marker="o",
        )
    if not val_df.empty:
        plt.plot(
            val_df["epoch"],
            val_df["eval_loss"],
            label="Validation Loss",
            color="#EF4444",
            linewidth=2,
            marker="s",
            markersize=8,
        )
    plt.title("Évolution de la Loss — Fine-tuning Qwen2.5-VL")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_evolution.png", dpi=160)
    plt.show()

    # 2. Dashboard 2x2 (Slides 25–26)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Fine-tuning Qwen2.5-VL avec LoRA", fontsize=20, fontweight="bold")

    def tracer(ax, colonne: str, titre: str, couleur: str, ylabel: str):
        if colonne not in historique.columns:
            ax.set_title(titre)
            ax.text(
                0.5,
                0.5,
                "Métrique indisponible",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return
        data = historique.dropna(subset=[colonne])
        ax.plot(
            data["step"],
            data[colonne],
            color=couleur,
            linewidth=2,
            marker="o",
            markersize=4,
        )
        ax.set_title(titre, fontsize=14, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    tracer(axes[0, 0], "loss", "Training Loss", "#4F46E5", "Loss")
    tracer(axes[0, 1], "eval_loss", "Validation Loss", "#EF4444", "Loss")
    tracer(axes[1, 0], "learning_rate", "Learning Rate", "#059669", "Learning Rate")
    tracer(axes[1, 1], "grad_norm", "Gradient Norm", "#D97706", "Gradient Norm")

    plt.tight_layout()
    plt.savefig(out_dir / "historique.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 3. Meilleure époque (Slide 27)
    if not val_df.empty:
        meilleur = val_df.loc[val_df["eval_loss"].idxmin()]
        print("Meilleure époque :", meilleur["epoch"])
        print("Meilleur step    :", int(meilleur["step"]))
        print("Validation Loss  :", round(float(meilleur["eval_loss"]), 4))
