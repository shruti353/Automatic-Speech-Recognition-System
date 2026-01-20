import torch
from torch.utils.data import DataLoader
from dataset import AudioDataset
from model import SimpleASR

# Dummy placeholders
files = ["data/raw/sample1.wav"]
texts = ["hello"]

dataset = AudioDataset(files, texts)
loader = DataLoader(dataset, batch_size=1)

model = SimpleASR()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(3):
    for audio, text in loader:
        audio = audio.unsqueeze(1)
        output = model(audio)
        loss = torch.rand(1)  # placeholder loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    print(f"Epoch {epoch+1} done")

torch.save(model.state_dict(), "asr_model.pt")