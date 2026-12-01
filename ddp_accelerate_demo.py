import os
from datetime import timedelta

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator

accelerator = Accelerator()

# Define a simple dataset
class SimpleDataset(Dataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return torch.tensor(idx, dtype=torch.float32)

# Define a simple model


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
    rank = accelerator.process_index
    dataset = MyDataset()
    dataloader = DataLoader(dataset, batch_size=2,shuffle=True)
    my_model = ToyModel()
    optimizer = optim.SGD(my_model.parameters(), lr=0.001)



    ddp_model, optimizer, dataloader = accelerator.prepare(my_model, optimizer, dataloader)
    loss_fn = nn.MSELoss()
   
    if rank == 0:
        print(f'rank {rank}: saving checkpoint', flush=True)
        torch.save(ddp_model.state_dict(), ckpt_path)

    print(f'rank {rank}: waiting at checkpoint barrier', flush=True)
    
    print(f'rank {rank}: loading checkpoint', flush=True)

    accelerator.print(
        f"backend={accelerator.distributed_type}, "
        f"processes={accelerator.num_processes}"
    )



    for epoch in range(10):
        for x in dataloader:
            print(f'epoch {epoch}, rank {rank} data: {x}')
            y = ddp_model(x)
            optimizer.zero_grad()
            loss = loss_fn(x, y)
            accelerator.backward(loss)
            optimizer.step()
            accelerator.print(f"epoch={epoch + 1}, last_local_loss={loss.item():.4f}")

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        model_to_save = accelerator.unwrap_model(ddp_model)
        torch.save(model_to_save.state_dict(), "model.pt")

if __name__ == '__main__':
    main()

'''
CUDA_VISIBLE_DEVICES=2,3 accelerate launch --multi_gpu --num_machines 1 --num_processes 2 ddp_accelerate_demo.py
'''
'''
CUDA_VISIBLE_DEVICES=2,3 accelerate launch \
  --use_deepspeed --zero_stage 2 --num_processes 2 \
  --mixed_precision no --gradient_accumulation_steps 1 ddp_accelerate_demo.py
'''

'''
这一份脚本可以搭配deepspeed使用，也可以搭配ddp使用

ddp 和 deepspeed 是分布式训练的两种方式，ddp 是 torch 自带的，而 deepspeed 是一个第三方库，可以提供更高级的分布式训练功能
但是都可以通过accelerate 来使用
'''

'''
可以把启动命令独立放到一个文件中，然后通过accelerate 来启动
CUDA_VISIBLE_DEVICES=2，3 accelerate launch \
  --config_file accelerate_zero2.yaml ddp_accelerate_demo.py
'''