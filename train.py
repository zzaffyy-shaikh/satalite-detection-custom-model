import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm  # Progress bar library
from satellite_model import SatelliteNet

def train_model():
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    
    # RTX 4050 6GB Optimization
    BATCH_SIZE = 32            
    ACCUMULATION_STEPS = 2    
    EPOCHS = 30

    stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*stats)
    ])

    train_ds = datasets.ImageFolder(r'C:\Users\ossam\Documents\Upwork Projects\satalite detection\data\EuroSAT\2750\splitted\train', transform=transform)
    val_ds = datasets.ImageFolder(r'C:\Users\ossam\Documents\Upwork Projects\satalite detection\data\EuroSAT\2750\splitted\val', transform=transform)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=4, pin_memory=True)

    model = SatelliteNet(num_classes=len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scaler = GradScaler() 
    best_acc = 0.0

    print(f"🚀 Satellite Net Training Started on: {torch.cuda.get_device_name(0)}")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        # Setup TQDM Progress Bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for i, (images, labels) in enumerate(pbar):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels) / ACCUMULATION_STEPS 
            
            scaler.scale(loss).backward()
            
            if (i + 1) % ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            
            train_loss += loss.item() * ACCUMULATION_STEPS
            pbar.set_postfix(loss=f"{train_loss/(i+1):.4f}")

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                with autocast():
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        print(f"📊 Epoch [{epoch+1}] Val Accuracy: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'best_satellite_model.pth')
            print(f"⭐ New Best Model Saved!")

if __name__ == "__main__":
    train_model()