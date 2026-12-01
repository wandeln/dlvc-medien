import torch
import time
from typing import List

device = "cuda"

def train_multiclass(
	epochs     : int,
	dataloader : torch.utils.data.DataLoader,
	model      : torch.nn.Module,
	optim      : torch.optim.Optimizer,
	max_duration : float = None,
	transform = None
) -> List:
	model.train()
	model = model.to(device)
	loss_curve = []
	loss_fn = torch.nn.CrossEntropyLoss()
	start = time.time()
	for epoch in range(epochs):
		for batch_idx, (images, lables) in enumerate(dataloader):
			if max_duration and (time.time() - start) > max_duration:
				break

			images = images.to(device)
			lables = lables.to(device)
			if transform is not None:
			  images = transform(images)
			
			predictions = model(images)
			loss_val = loss_fn(predictions, lables)
			
			loss_val.backward()
			optim.step()
			optim.zero_grad() 

			loss_curve.append(loss_val.item())
			print(f"\r Epoch {epoch}/{epochs} - {batch_idx}/{len(dataloader)}: {loss_val.item():.04f}", end="")
		else:
			continue
		break
	print(f" Training took {time.time() - start} seconds")
	return loss_curve

@torch.no_grad()
def evaluate(
	dataloader : torch.utils.data.DataLoader,
	model      : torch.nn.Module,
) -> float:
	accuracy = 0.
	model.eval()
	for step, (images, labels) in enumerate(dataloader):
		images = images.to(device)
		labels = labels.to(device)
		predictions = torch.argmax(model(images), dim=-1)
		accuracy += torch.sum((predictions == labels).float())
	return 100.*accuracy/len(dataloader.dataset)
