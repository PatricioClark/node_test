import torch
import torch.nn as nn
import torch.optim as optim

print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.current_device())
