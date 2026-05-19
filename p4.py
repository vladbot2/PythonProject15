import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

print("Завдання 4")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = transforms.ToTensor()

train = torchvision.datasets.MNIST("./data", train=True, download=True, transform=data)
test = torchvision.datasets.MNIST("./data", train=False, download=True, transform=data)

trainLoad = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True)
testLoad = torch.utils.data.DataLoader(test, batch_size=64)


class Net1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class Net2(nn.Module):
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


def teach(model, clip):
    model = model.to(device)
    lossFunc = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):
        for img, ans in trainLoad:
            img = img.to(device)
            ans = ans.to(device)
            opt.zero_grad()
            out = model(img)
            loss = lossFunc(out, ans)
            loss.backward()

            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            opt.step()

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

    return good / all, testLoss / len(testLoad)


acc1, loss1 = teach(Net1(), False)
acc2, loss2 = teach(Net2(), True)

print("Конфігурація | Accuracy | Loss | Примітка")
print("Без нормалізації |", round(acc1, 4), "|", round(loss1, 4), "| вихідна модель")
print("BatchNorm + Dropout |", round(acc2, 4), "|", round(loss2, 4), "| поліпшена стабільність")
