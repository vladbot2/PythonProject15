import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

print("Завдання 3")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = transforms.ToTensor()
train = torchvision.datasets.MNIST("./data", train=True, download=True, transform=data)
trainLoad = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True)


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
    arr = []

    for epoch in range(10):
        sumLoss = 0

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
            sumLoss += loss.item()

        arr.append(sumLoss / len(trainLoad))
        print("Епоха", epoch + 1, "готова")

    return arr


loss1 = teach(Net1(), False)
loss2 = teach(Net2(), True)

plt.plot(range(1, 11), loss1, label="Без нормалізації")
plt.plot(range(1, 11), loss2, label="BatchNorm Dropout")
plt.xlabel("Епоха")
plt.ylabel("Loss")
plt.title("Порівняння")
plt.legend()
plt.show()
