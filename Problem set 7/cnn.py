import torch
import torchvision
from torchvision import transforms

# Load all of the images 
transformation = transforms.Compose([ 
# transform to tensors 
transforms.ToTensor(), 
# Normalize the pixel values (in R, G, and B channels) 
transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
]) 
# Load all of the images, transforming them 
full_dataset = torchvision.datasets.ImageFolder( 
root=data_path, 
transform=transformation 
) 
# Split into training (70% and testing (30%) datasets) 
train_size = int(0.7 * len(full_dataset)) 
test_size = len(full_dataset) - train_size 
train_dataset, test_dataset = torch.utils.data.random_split(full_dataset, 
[train_size, test_size])