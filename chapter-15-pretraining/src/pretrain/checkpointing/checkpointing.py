"""
Checkpointing & Fault Tolerance para Treino Longo
"""

import os
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import save, load
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
import time
import signal
from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class CheckpointConfig:
    checkpoint_dir: str
    interval: int = 500
    max_checkpoints: int = 5
    async_save: bool = True


class CheckpointManager:
    def __init__(
        self,
        config: CheckpointConfig,
        model,
        optimizer,
        scheduler,
        rank: int,
    ):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.rank = rank
        self.checkpoint_dir = config.checkpoint_dir
        self.interval = config.interval
        self.max_checkpoints = config.max_checkpoints
        self.async_save = config.async_save
        
        signal.signal(signal.SIGTERM, self._signal_handler)
        signal.signal(signal.SIGINT, self._signal_handler)
        self.should_save = False
    
    def _signal_handler(self, signum, frame):
        print(f"Rank {self.rank}: Received signal {signum}, requesting checkpoint...")
        self.should_save = True
    
    def maybe_save(self, step: int, epoch: int, force: bool = False):
        if force or self.should_save or (step % self.interval == 0 and step > 0):
            self.save_checkpoint(step, epoch)
            self.should_save = False
            self._cleanup_old_checkpoints()
    
    def save_checkpoint(self, step: int, epoch: int):
        """Salva checkpoint sharded (FSDP/DeepSpeed compatible)"""
        checkpoint_dir = f"{self.checkpoint_dir}/step_{step}"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        model_state = get_model_state_dict(self.model)
        optim_state = get_optimizer_state_dict(self.model, self.optimizer)
        
        state_dict = {
            'model': model_state,
            'optimizer': optim_state,
            'scheduler': self.scheduler.state_dict() if self.scheduler else {},
            'metadata': {
                'step': step,
                'epoch': epoch,
                'timestamp': time.time(),
                'rank': self.rank,
                'world_size': dist.get_world_size(),
            }
        }
        
        if self.async_save:
            save(state_dict, checkpoint_dir)
        else:
            save(state_dict, checkpoint_dir)
        
        if self.rank == 0:
            metadata = {
                'step': step,
                'epoch': epoch,
                'timestamp': time.time(),
                'world_size': dist.get_world_size(),
            }
            torch.save(metadata, f"{checkpoint_dir}/metadata.pt")
        
        dist.barrier()
        print(f"Rank {self.rank}: Checkpoint saved at step {step}")
    
    def _cleanup_old_checkpoints(self):
        """Mantém apenas os N mais recentes"""
        if self.rank != 0:
            return
        
        import shutil
        
        checkpoints = sorted(
            [
                d
                for d in os.listdir(self.checkpoint_dir)
                if d.startswith('step_')
            ],
            key=lambda x: int(x.split('_')[1]),
        )
        
        while len(checkpoints) > self.max_checkpoints:
            old = checkpoints.pop(0)
            shutil.rmtree(os.path.join(self.checkpoint_dir, old))
            print(f"Removed old checkpoint: {old}")
    
    def load_latest(
        self, model, optimizer, scheduler
    ) -> tuple:
        """Carrega checkpoint mais recente"""
        if self.rank != 0:
            checkpoints = []
        else:
            checkpoints = sorted(
                [
                    d
                    for d in os.listdir(self.checkpoint_dir)
                    if d.startswith('step_')
                ],
                key=lambda x: int(x.split('_')[1]),
            )
        
        latest = [None]
        if self.rank == 0 and checkpoints:
            latest[0] = checkpoints[-1]
        
        dist.broadcast_object_list(latest, src=0)
        latest = latest[0]
        
        if latest is None:
            return 0, 0
        
        checkpoint_dir = os.path.join(self.checkpoint_dir, latest)
        print(f"Rank {self.rank}: Loading checkpoint {latest}")
        
        state_dict = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        
        load(state_dict, checkpoint_dir)
        
        metadata = torch.load(f"{checkpoint_dir}/metadata.pt")
        
        return metadata['step'], metadata['epoch']


import threading
import queue


class AsyncCheckpointManager:
    def __init__(self, checkpoint_dir: str, max_queue: int = 2):
        self.checkpoint_dir = checkpoint_dir
        self.queue = queue.Queue(maxsize=max_queue)
        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.worker.start()
    
    def _worker(self):
        while True:
            item = self.queue.get()
            if item is None:
                break
            step, state_dict, checkpoint_dir = item
            try:
                save(state_dict, checkpoint_dir)
                print(f"Async checkpoint saved: {checkpoint_dir}")
            except Exception as e:
                print(f"Async checkpoint failed: {e}")
            finally:
                self.queue.task_done()
    
    def save_async(self, step: int, state_dict: Dict[str, Any], checkpoint_dir: str):
        """Non-blocking save"""
        try:
            self.queue.put((step, state_dict, checkpoint_dir), timeout=1)
        except queue.Full:
            print("Checkpoint queue full, skipping async save")
    
    def shutdown(self):
        self.queue.put(None)
        self.worker.join()
