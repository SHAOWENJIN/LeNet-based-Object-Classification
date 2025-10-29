import torch.nn as nn
import torch.nn.functional as F


class LeNet5(nn.Module):
    def __init__(self):
        # 初始化网络结构
        super(LeNet5, self).__init__()
        # 卷积层 32x32x3
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        # 16x16x16
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        # 8x8x32
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        # 最大池化层
        self.pool = nn.MaxPool2d(2, 2)
        #  (64 * 4 * 4 -> 500)
        self.fc1 = nn.Linear(64 * 4 * 4, 500)
        # (500 -> 10)
        self.fc2 = nn.Linear(500, 10)
        # dropout层 (p=0.3)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
    # 正向传播过程
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 64 * 4 * 4)
        # dropout 防止过拟合
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        # dropout 防止过拟合
        x = self.dropout(x)
        x = self.fc2(x)
        return x

