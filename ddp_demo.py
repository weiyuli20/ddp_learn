import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel

def setup():
    device_id = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device_id)
    print(f'pid={os.getpid()} local_rank={device_id}: initializing NCCL on cuda:{device_id}', flush=True)
    dist.init_process_group('nccl', timeout=timedelta(seconds=60))
    return device_id


def cleanup():
    dist.destroy_process_group()


class ToyModel(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def forward(self, x):
        return self.layer(x)


class MyDataset(Dataset):

    def __init__(self):
        super().__init__()
        self.data = torch.tensor([1, 2, 3, 4], dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index:index + 1]


ckpt_path = 'tmp.pth'


def main():
    device_id = setup()
    rank = dist.get_rank()
    print(f'rank {rank}: NCCL initialized, creating model on cuda:{device_id}', flush=True)

    dataset = MyDataset()
    sampler = DistributedSampler(dataset)
    dataloader = DataLoader(dataset, batch_size=2, sampler=sampler)

    model = ToyModel().to(device_id)
    print(f'rank {rank}: synchronizing DDP model', flush=True)
    ddp_model = DistributedDataParallel(model, device_ids=[device_id])
    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(ddp_model.parameters(), lr=0.001)

    if rank == 0:
        print(f'rank {rank}: saving checkpoint', flush=True)
        torch.save(ddp_model.state_dict(), ckpt_path)

    print(f'rank {rank}: waiting at checkpoint barrier', flush=True)
    dist.barrier(device_ids=[device_id])
    print(f'rank {rank}: loading checkpoint', flush=True)

    map_location = {'cuda:0': f'cuda:{device_id}'}
    state_dict = torch.load(ckpt_path, map_location=map_location)
    print(f'rank {rank}: {state_dict}')
    ddp_model.load_state_dict(state_dict)

    for epoch in range(10):
        sampler.set_epoch(epoch)
        for x in dataloader:
            print(f'epoch {epoch}, rank {rank} data: {x}')
            x = x.to(device_id)
            y = ddp_model(x)
            optimizer.zero_grad()
            loss = loss_fn(x, y)
            loss.backward()
            optimizer.step()

    cleanup()


if __name__ == '__main__':
    main()

'''
CUDA_VISIBLE_DEVICES=2,3 python -m torch.distributed.run --standalone --nproc_per_node=2 ddp_demo.py

'''
