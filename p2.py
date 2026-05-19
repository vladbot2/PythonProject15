import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

print("Завдання 2")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = transforms.ToTensor()

train = torchvision.datasets.MNIST("./data", train=True, download=True, transform=data)
test = torchvision.datasets.MNIST("./data", train=False, download=True, transform=data)

trainLoad = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True)
testLoad = torch.utils.data.DataLoader(test, batch_size=64)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.3)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.drop(self.relu(self.bn1(self.conv1(x)))))
        x = self.pool(self.drop(self.relu(self.bn2(self.conv2(x)))))
        x = x.view(x.size(0), -1)
        x = self.drop(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


model = Net().to(device)
lossFunc = nn.CrossEntropyLoss()
opt = optim.Adam(model.parameters(), lr=0.001)
lossList = []

for epoch in range(10):
    sumLoss = 0
    model.train()

    for img, ans in trainLoad:
        img = img.to(device)
        ans = ans.to(device)

        opt.zero_grad()
        out = model(img)
        loss = lossFunc(out, ans)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        sumLoss += loss.item()

    oneLoss = sumLoss / len(trainLoad)
    lossList.append(oneLoss)
    print("Епоха", epoch + 1, "loss", round(oneLoss, 4))

good = 0
all = 0
testLoss = 0
model.eval()

with torch.no_grad():
    for img, ans in testLoad:
        img = img.to(device)
        ans = ans.to(device)
        out = model(img)
        loss = lossFunc(out, ans)
        pred = torch.argmax(out, 1)
        all += ans.size(0)
        good += (pred == ans).sum().item()
        testLoss += loss.item()

print("Втрати за епохами", [round(x, 4) for x in lossList])
print("Accuracy", round(good / all, 4))
print("Loss", round(testLoss / len(testLoad), 4))
