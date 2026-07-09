import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from app.models.Assignment3_gan import Generator, Discriminator


NOISE_DIM = 100


# Normalizing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Loading MNIST dataset
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Create models
generator = Generator(noise_dim=NOISE_DIM).to(device)
discriminator = Discriminator().to(device)

# GAN training uses BCE-with-logits since the Discriminator's last layer
# is a plain Linear layer (no explicit Sigmoid)
criterion = nn.BCEWithLogitsLoss()

optimizer_g = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_d = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

epochs = 30

for epoch in range(epochs):
    running_loss_g = 0.0
    running_loss_d = 0.0

    for real_images, _ in train_loader:
        real_images = real_images.to(device)
        batch_size = real_images.size(0)

        real_labels = torch.ones(batch_size, 1, device=device)
        fake_labels = torch.zeros(batch_size, 1, device=device)

        # Train Discriminator
        noise = torch.randn(batch_size, NOISE_DIM, device=device)
        fake_images = generator(noise)

        optimizer_d.zero_grad()

        real_output = discriminator(real_images)
        loss_d_real = criterion(real_output, real_labels)

        fake_output = discriminator(fake_images.detach())
        loss_d_fake = criterion(fake_output, fake_labels)

        loss_d = loss_d_real + loss_d_fake
        loss_d.backward()
        optimizer_d.step()

        # Train Generator 
        optimizer_g.zero_grad()

        fake_output = discriminator(fake_images)
        loss_g = criterion(fake_output, real_labels)  # wants discriminator to think these are real

        loss_g.backward()
        optimizer_g.step()

        running_loss_d += loss_d.item()
        running_loss_g += loss_g.item()

    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"D Loss: {running_loss_d / len(train_loader):.4f}, "
        f"G Loss: {running_loss_g / len(train_loader):.4f}"
    )

# Save trained generator (only the generator is needed at inference time)
torch.save(
    generator.state_dict(),
    "mnist_generator.pth"
)

print("Training complete.")
print("Generator saved as mnist_generator.pth")
