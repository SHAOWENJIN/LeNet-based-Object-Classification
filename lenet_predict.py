# 导入相应的库
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

from lenet5 import LeNet5

# 设置参数
batch_size = 10
size = 32
# 载入数据，进行预处理

transform = transforms.Compose(
    [
        transforms.Resize(size),  # 缩放
        transforms.CenterCrop((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])])

# 加载数据
testset = torchvision.datasets.CIFAR10(root='G:/大学/学习/2-2人工神经网络/人工神经网络实验/课程设计/基于LeNet网络实现物体分类/data', train=False,
                                       download=False, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,shuffle=True)

classes = ('airplane', 'automobile', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# 封装可视化函数
def imshow(img):
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()


# 预测主函数
if __name__ == '__main__':
    # 加载模型
    PATH = 'cifar_net10.pth'  # 模型路径
    net = LeNet5()
    net.load_state_dict(torch.load(PATH))

    # 可视化每类中的 10 幅图像
    num = 0
    for i, data in enumerate(testloader, 0):
        num += 1
        if num > 10:
            break
        images, labels = data
        print(' '.join(f'{classes[labels[j]]:10s}' for j in range(batch_size)))
        imshow(torchvision.utils.make_grid(images))

    # 准确度
    test_acc = 0.0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            # 计算预测值与真实值相等的个数，也就是accuracy
            test_correct = (predicted == labels).sum()
            # 对每一个batch累加统计准确率
            test_acc += test_correct.item()
    print("测试集===>")
    print('Acc: {:.6f}'.format(test_acc / (len(testset))))

    # 自选图片进行预测

    img_path = "G:/大学/学习/2-2人工神经网络/人工神经网络实验/课程设计/基于LeNet网络实现物体分类/test_imgs/图片4 马/3.jpg"  # 自选图片路径
    img = Image.open(img_path).convert('RGB')  # 读取图像
    img = transform(img)  # 图像预处理
    img = img.unsqueeze(0)
    output = net(img)
    value, predicted = torch.max(output.data, 1)
    print("自选图片===>")
    print("类别:", predicted.item())
    pred_class = classes[predicted.item()]
    print("分类:", pred_class)
