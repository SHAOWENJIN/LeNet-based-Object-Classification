# 导入相应的库
import torch
import torchvision
import torchvision.transforms as transforms
from torch import nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from lenet5 import LeNet5

# 设置参数
batch_size = 64  # 每次投放数量
epochs = 10  # 迭代次数
size = 32  # 尺寸
# 载入数据，进行预处理
transform = transforms.Compose(
    [
        transforms.Resize(size),  # 缩放
        transforms.CenterCrop((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])])

trainset = torchvision.datasets.CIFAR10(root='G:/大学/学习/2-2人工神经网络/人工神经网络实验/课程设计/基于LeNet网络实现物体分类/data',
                                        train=True,
                                        download=False, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                          shuffle=True)

testset = torchvision.datasets.CIFAR10(root='G:/大学/学习/2-2人工神经网络/人工神经网络实验/课程设计/基于LeNet网络实现物体分类/data',
                                       train=False,
                                       download=False, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                         shuffle=True)

classes = ('airplane', 'automobile', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# 打印数据集大小
print(trainset)
print("Number of trainset:", len(trainset))
print("Number of testset:", len(testset))


# 可视化
def imshow(img):
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()


if __name__ == '__main__':
    # LeNet5初始化并打印网络结构
    net = LeNet5()
    # 是否存在GPU
    if torch.cuda.is_available():
        net = net.cuda()
    # 打印网络结构
    print(net)
    # 训练数据
    # 损失函数与优化器
    criterion = nn.CrossEntropyLoss()
    # 初始参数
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001,
                                 betas=(0.9, 0.999), eps=1e-08,
                                 weight_decay=0, amsgrad=False)

    print('开始训练')
    for epoch in range(epochs):
        # 损失函数
        train_loss = 0.0
        # 准确度
        train_acc = 0.0
        for i, data in enumerate(trainloader, 0):
            # 获取输出
            inputs, labels = data
            # 检测是否存在GPU
            if torch.cuda.is_available():
                inputs = inputs.cuda()
                labels = labels.cuda()

            # 梯度清零
            optimizer.zero_grad()
            # 前向传播
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            # 反向传播
            loss.backward()
            # 执行下一步更新
            optimizer.step()
            # 计算总loss（平均loss×样本数）
            train_loss += loss.item() * labels.size(0)
            # 准确度分析
            _, predicted = torch.max(outputs.data, 1)
            # 计算预测值与真实值相等的个数，也就是accuracy
            train_correct = (predicted == labels).sum()
            # 对每个batch的accuracy进行累加
            train_acc += train_correct.item()
        # 迭代完一次打印LOSS与ACC
        print('epoch:{:d}==> Train Loss: {:.6f}, Acc: {:.6f}'.format((epoch + 1), train_loss / (len(trainset)),
                                                                     train_acc / (len(trainset))))
    print('训练完成')

    # 模型的保存
    PATH = 'cifar_net10.pth'
    torch.save(net.state_dict(), PATH)
