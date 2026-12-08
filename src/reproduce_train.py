#!/usr/bin/env python3
"""Reproducible training with resumable, atomic batch checkpoints."""
import argparse
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from networks.train_script import Trainer
from networks.networks import combined_loss

SEED = 20261208
STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True
    print('\nStop requested; finishing the current batch before saving.', flush=True)


def atomic_save(state, path):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/config.yaml')
    parser.add_argument('--run-dir', default='runs/baseline')
    parser.add_argument('--epochs', type=int, default=1, help='Total epochs, including completed epochs (maximum 100).')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint-batches', type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100 or args.checkpoint_batches < 1:
        parser.error('epochs must be 1..100 and checkpoint-batches must be positive')
    run_dir = Path(args.run_dir)
    checkpoint = run_dir / 'latest.pt'
    if checkpoint.exists() and not args.resume:
        parser.error('Checkpoint exists; use --resume or choose a different run directory.')
    if args.resume and not checkpoint.exists():
        parser.error('No checkpoint found to resume.')
    run_dir.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    trainer = Trainer(args.config)
    # The dataset is generated with a fixed seed before checkpoint RNG is restored.
    config = trainer.config
    state = {'epoch': 0, 'next_batch': 0, 'sums': [0., 0., 0.], 'count': 0}
    if args.resume:
        saved = torch.load(checkpoint, map_location=trainer.device, weights_only=False)
        if saved['config'] != config or saved['seed'] != SEED:
            raise ValueError('Configuration or dataset seed differs from the saved run.')
        trainer.model.load_state_dict(saved['model'])
        for obj, data in zip(trainer.optimizers, saved['optimizers']): obj.load_state_dict(data)
        for obj, data in zip(trainer.schedulers, saved['schedulers']): obj.load_state_dict(data)
        trainer.train_losses = saved['train_losses']
        trainer.val_losses = saved['val_losses']
        trainer.best_val_loss = saved['best_val_loss']
        trainer.patience_counter = saved['patience_counter']
        state = saved['progress']
        torch.set_rng_state(saved['torch_rng'].cpu())
        if torch.cuda.is_available() and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        print(f"Resumed epoch {state['epoch'] + 1}, batch {state['next_batch']}", flush=True)

    def save():
        atomic_save({'config': config, 'seed': SEED, 'progress': state,
                     'model': trainer.model.state_dict(),
                     'optimizers': [o.state_dict() for o in trainer.optimizers],
                     'schedulers': [s.state_dict() for s in trainer.schedulers],
                     'train_losses': trainer.train_losses, 'val_losses': trainer.val_losses,
                     'best_val_loss': trainer.best_val_loss, 'patience_counter': trainer.patience_counter,
                     'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, checkpoint)

    if not args.resume:
        save()
    dataset = trainer.train_loader.dataset
    batch_size = config['training']['batch_size']['train']
    while state['epoch'] < args.epochs and not STOP:
        epoch = state['epoch']
        started = time.time()
        generator = torch.Generator().manual_seed(SEED + epoch)
        indices = torch.randperm(len(dataset), generator=generator).tolist()
        start = state['next_batch'] * batch_size
        # A separate generator prevents DataLoader initialization changing model RNG on resume.
        loader = DataLoader(Subset(dataset, indices[start:]), batch_size=batch_size,
                            shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(SEED + epoch))
        total_batches = (len(dataset) + batch_size - 1) // batch_size
        trainer.model.train()
        mse_only = epoch < trainer.gnll_start_epoch
        for batch in loader:
            inputs = [batch[k].to(trainer.device) for k in ('imu1_data', 'imu2_data', 'imu3_data', 'dvl_data')]
            target = batch['ground_truth'].to(trainer.device)
            values = np.zeros(3)
            for model, optimizer in zip(trainer.model.models, trainer.optimizers):
                optimizer.zero_grad()
                velocity, log_std = model(*inputs)
                _, mse, gnll = combined_loss(velocity, log_std, target, 1., 1.)
                loss = mse if mse_only else gnll
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                values += [loss.item(), mse.item(), gnll.item()]
            values /= len(trainer.model.models)
            state['sums'] = (np.array(state['sums']) + values).tolist()
            state['count'] += 1
            state['next_batch'] += 1
            if state['next_batch'] % args.checkpoint_batches == 0 or STOP:
                save()
                print(f"Epoch {epoch + 1}, batch {state['next_batch']}/{total_batches}, loss {values[0]:.5f}; checkpoint saved", flush=True)
            if STOP:
                print(f'Interrupted; resume from {checkpoint}', flush=True)
                return
        val_loss, val_mse, val_gnll = trainer.validate(epoch)
        for scheduler in trainer.schedulers: scheduler.step(val_loss)
        train_loss, train_mse, train_gnll = np.array(state['sums']) / state['count']
        trainer.train_losses.append(float(train_loss))
        trainer.val_losses.append(float(val_loss))
        if epoch + 1 == trainer.gnll_start_epoch: trainer.patience_counter = 0
        if val_loss < trainer.best_val_loss:
            trainer.best_val_loss = float(val_loss)
            trainer.patience_counter = 0
            trainer.save_models(run_dir / 'best')
        else:
            trainer.patience_counter += 1
        state = {'epoch': epoch + 1, 'next_batch': 0, 'sums': [0., 0., 0.], 'count': 0}
        save()
        print(f"Epoch {epoch + 1}: train={train_loss:.6f} val={val_loss:.6f} train_mse={train_mse:.6f} val_mse={val_mse:.6f} train_gnll={train_gnll:.6f} val_gnll={val_gnll:.6f} elapsed={time.time()-started:.1f}s", flush=True)
        if trainer.patience_counter >= trainer.patience:
            print('Early stopping.', flush=True)
            break
    print(f'Checkpoint: {checkpoint}', flush=True)


if __name__ == '__main__':
    main()
