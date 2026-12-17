import torch
from open_neon import NeonConfig, OpenNeon

config = NeonConfig.small()

model = OpenNeon(config)

print(model)

x = torch.randint(0, config.vocab_size, (2, 32))

y = torch.randint(0, config.vocab_size, (2, 32))

out = model(x, targets=y)

print(out.logits.shape, out.loss.item())
