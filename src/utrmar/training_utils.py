"""Small training utilities for the public UTRMAR package."""
import os
import time
from collections import defaultdict
import torch
import torch.distributed as dist


def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def get_world_size():
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def init_distributed_mode(args):
    args.distributed = int(os.environ.get('WORLD_SIZE', '1')) > 1
    args.rank = int(os.environ.get('RANK', '0'))
    args.world_size = int(os.environ.get('WORLD_SIZE', '1'))
    args.gpu = int(os.environ.get('LOCAL_RANK', '0'))
    if args.distributed:
        backend = 'nccl' if str(args.device).startswith('cuda') else 'gloo'
        if backend == 'nccl':
            torch.cuda.set_device(args.gpu)
        dist.init_process_group(backend=backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)
        dist.barrier()


class Average:
    def __init__(self):
        self.total, self.count = 0., 0

    @property
    def global_avg(self):
        return self.total / self.count if self.count else 0.

    def update(self, value):
        self.total += float(value)
        self.count += 1


class MetricLogger:
    def __init__(self, delimiter='  '):
        self.meters = defaultdict(Average)
        self.delimiter = delimiter

    def update(self, **values):
        for name, value in values.items():
            if value is not None:
                self.meters[name].update(value)

    def log_every(self, iterable, print_freq, header=''):
        started = time.monotonic()
        for index, batch in enumerate(iterable):
            yield batch
            if index % print_freq == 0 and is_main_process():
                stats = self.delimiter.join(f'{k}: {v.global_avg:.4f}' for k, v in self.meters.items())
                print(f'{header} [{index}] {stats}', flush=True)
        if is_main_process():
            print(f'{header} completed in {time.monotonic()-started:.1f}s', flush=True)

    def synchronize_between_processes(self):
        if not is_dist_avail_and_initialized():
            return
        device = torch.device('cuda', torch.cuda.current_device()) if dist.get_backend() == 'nccl' else torch.device('cpu')
        for average in self.meters.values():
            values = torch.tensor([average.total, average.count], dtype=torch.float64, device=device)
            dist.all_reduce(values)
            average.total, average.count = values.tolist()


def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    groups = [{'params': [], 'weight_decay': 0.}, {'params': [], 'weight_decay': weight_decay}]
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            exempt = parameter.ndim == 1 or name.endswith('.bias') or name in skip_list or 'diffloss' in name
            groups[0 if exempt else 1]['params'].append(parameter)
    return groups


class NativeScalerWithGradNormCount:
    def __init__(self):
        self.scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True):
        self.scaler.scale(loss).backward(create_graph=create_graph)
        if not update_grad:
            return None
        self.scaler.unscale_(optimizer)
        params = list(parameters) if parameters is not None else [p for g in optimizer.param_groups for p in g['params']]
        norm = torch.nn.utils.clip_grad_norm_(params, float('inf') if clip_grad is None else clip_grad)
        self.scaler.step(optimizer)
        self.scaler.update()
        return norm

    def state_dict(self):
        return self.scaler.state_dict()

    def load_state_dict(self, state):
        self.scaler.load_state_dict(state)
