# scripts/train.py
"""
Entry point de treino com Hydra + Lightning-style Trainer.
Uso: python -m scripts.train experiment.name=meu_exp model.hidden_dims=[1024,512]
"""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import logging
from pathlib import Path

from meu_projeto.utils.seeding import set_seed
from meu_projeto.utils.logging import setup_logging
from meu_projeto.training.trainer import Trainer
from meu_projeto.training.distributed import setup_ddp, cleanup_ddp
from meu_projeto.data.datamodule import DataModule
from meu_projeto.models.registry import create_model
from meu_projeto.training.optimizers import create_optimizer, create_scheduler
from meu_projeto.training.callbacks import create_callbacks

log = logging.getLogger(__name__)

@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # ---------------------------------------------------------
    # SETUP INICIAL
    # ---------------------------------------------------------
    OmegaConf.resolve(cfg)

    if cfg.get("verbose", False):
        print(OmegaConf.to_yaml(cfg))

    set_seed(cfg.experiment.seed)
    setup_logging(cfg.logging)
    log.info(f"Iniciando experimento: {cfg.experiment.name}")
    log.info(f"Config: {OmegaConf.to_yaml(cfg, resolve=True)}")

    # ---------------------------------------------------------
    # DISTRIBUÍDO (DDP/FSDP)
    # ---------------------------------------------------------
    rank, world_size, local_rank = setup_ddp(cfg.hardware)
    is_main_process = rank == 0

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    # ---------------------------------------------------------
    # DATA
    # ---------------------------------------------------------
    datamodule = DataModule(cfg.data)
    datamodule.setup()
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    test_loader = datamodule.test_dataloader()

    if is_main_process:
        log.info(f"Data: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")
        log.info(f"Batch size: {cfg.data.batch_size}, Workers: {cfg.data.num_workers}")

    # ---------------------------------------------------------
    # MODEL
    # ---------------------------------------------------------
    model = create_model(cfg.model)
    model.to(device)

    if cfg.trainer.get("compile", False):
        model = torch.compile(model, mode="reduce-overhead")
        if is_main_process:
            log.info("Model compiled with torch.compile")

    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=cfg.trainer.get("find_unused_parameters", False),
        )

    if is_main_process:
        n_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info(f"Model: {n_params:,} params ({n_trainable:,} trainable)")

    # ---------------------------------------------------------
    # OPTIMIZER & SCHEDULER
    # ---------------------------------------------------------
    optimizer = create_optimizer(model, cfg.optimizer)
    scheduler = create_scheduler(optimizer, cfg.scheduler, cfg.trainer.max_epochs)

    # ---------------------------------------------------------
    # CALLBACKS
    # ---------------------------------------------------------
    callbacks = create_callbacks(cfg.callbacks, cfg.checkpoint, cfg.early_stopping)

    # ---------------------------------------------------------
    # TRAINER
    # ---------------------------------------------------------
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        callbacks=callbacks,
        device=device,
        cfg=cfg.trainer,
        rank=rank,
        world_size=world_size,
    )

    # ---------------------------------------------------------
    # EXECUTAR
    # ---------------------------------------------------------
    try:
        trainer.fit()

        if is_main_process and cfg.trainer.get("run_test", True):
            log.info("Carregando best checkpoint para teste final...")
            trainer.load_best_checkpoint()
            test_metrics = trainer.test()
            log.info(f"Test metrics: {test_metrics}")

    except KeyboardInterrupt:
        log.warning("Treino interrompido pelo usuário")
    except Exception as e:
        log.exception(f"Erro durante treino: {e}")
        raise
    finally:
        cleanup_ddp()

    if is_main_process:
        log.info("✅ Treino finalizado com sucesso!")

if __name__ == "__main__":
    main()