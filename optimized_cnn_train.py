import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR

class OptimizedDigitCNN(nn.Module):
    def __init__(self):
        super(OptimizedDigitCNN, self).__init__()

        # 卷积层1: 1 -> 32
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # 卷积层2: 32 -> 64
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)

        # 卷积层3: 64 -> 128
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 卷积层4: 128 -> 128
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.25)

        # 全连接层
        self.fc1 = nn.Linear(128 * 7 * 7, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.dropout3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.bn6 = nn.BatchNorm1d(256)
        self.dropout4 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        # 第一个卷积块
        x = F.relu(self.bn1(self.conv1(x)))

        # 第二个卷积块
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)

        # 第三个卷积块
        x = F.relu(self.bn3(self.conv3(x)))

        # 第四个卷积块
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.relu(self.bn5(self.fc1(x)))
        x = self.dropout3(x)
        x = F.relu(self.bn6(self.fc2(x)))
        x = self.dropout4(x)
        x = self.fc3(x)
        return x

def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)

    # 超参数设置
    BATCH_SIZE = 128
    EPOCHS = 20
    LEARNING_RATE = 0.001

    # 检查设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 加载数据
    print('加载数据中...')
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')

    # 准备训练数据
    X_train = train_df.iloc[:, 1:].values.astype(np.float32) / 255.0
    y_train = train_df.iloc[:, 0].values.astype(np.int64)

    # 准备测试数据
    X_test = test_df.values.astype(np.float32) / 255.0

    # 重塑为图像格式
    X_train = X_train.reshape(-1, 1, 28, 28)
    X_test = X_test.reshape(-1, 1, 28, 28)

    # 转换为Tensor
    X_train_tensor = torch.tensor(X_train)
    y_train_tensor = torch.tensor(y_train)
    X_test_tensor = torch.tensor(X_test)

    # 创建数据集
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

    # 划分训练集和验证集
    val_ratio = 0.15
    val_size = int(len(train_dataset) * val_ratio)
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

    print(f'训练样本数: {train_size}')
    print(f'验证样本数: {val_size}')
    print(f'测试样本数: {len(X_test)}')

    # 初始化模型
    model = OptimizedDigitCNN().to(device)
    print('模型结构:')
    print(model)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=8, gamma=0.5)

    # 训练过程
    print('\n开始训练...')
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # 训练阶段
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()

        train_loss = total_loss / len(train_loader)
        train_acc = 100.0 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        # 验证阶段
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += batch_y.size(0)
                val_correct += predicted.eq(batch_y).sum().item()

        val_loss = val_loss / len(val_loader)
        val_acc = 100.0 * val_correct / val_total
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # 学习率调整
        scheduler.step()

        print(f'第[{epoch+1}/{EPOCHS}]轮 训练损失: {train_loss:.4f} 训练准确率: {train_acc:.2f}% | 验证损失: {val_loss:.4f} 验证准确率: {val_acc:.2f}%')

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'optimized_best_model.pth')
            print(f'保存最佳模型，验证准确率: {best_val_acc:.2f}%')

    print(f'\n最佳验证准确率: {best_val_acc:.2f}%')

    # 绘制训练曲线
    plt.figure(figsize=(12, 5))

    # 损失曲线
    plt.subplot(1, 2, 1)
    epochs_range = range(1, EPOCHS + 1)
    plt.plot(epochs_range, train_losses, 'b-o', label='训练损失', linewidth=2)
    plt.plot(epochs_range, val_losses, 'r-o', label='验证损失', linewidth=2)
    plt.xlabel('轮次')
    plt.ylabel('损失')
    plt.title('训练和验证损失')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_accuracies, 'b-o', label='训练准确率', linewidth=2)
    plt.plot(epochs_range, val_accuracies, 'r-o', label='验证准确率', linewidth=2)
    plt.xlabel('轮次')
    plt.ylabel('准确率 (%)')
    plt.title('训练和验证准确率')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('optimized_cnn_training_results.png', dpi=150)
    plt.show()
    print('训练曲线已保存到 optimized_cnn_training_results.png')

    # 使用最佳模型进行预测
    print('\n使用最佳模型进行预测...')
    model.load_state_dict(torch.load('optimized_best_model.pth'))
    model.eval()

    with torch.no_grad():
        X_test_tensor = X_test_tensor.to(device)
        outputs = model(X_test_tensor)
        predictions = outputs.argmax(dim=1).cpu().numpy()

    # 生成提交文件
    submission = pd.DataFrame({
        'ImageId': range(1, len(predictions) + 1),
        'Label': predictions
    })
    submission.to_csv('optimized_digit_recognition_submission.csv', index=False)
    print(f'\n提交文件已保存到 optimized_digit_recognition_submission.csv')
    print(f'前10个预测结果: {predictions[:10]}')

    # 保存最终模型
    torch.save(model.state_dict(), 'final_optimized_digit_cnn_model.pth')
    print('最终模型已保存到 final_optimized_digit_cnn_model.pth')

    # 检查是否达到目标准确率
    final_acc = best_val_acc
    print(f'\n最佳验证准确率: {final_acc:.2f}%')
    if final_acc >= 98.0:
        print('🎉 恭喜！达到了98%以上的准确率目标！')
        return True
    else:
        print('⚠️  未达到98%目标')
        return False

if __name__ == '__main__':
    success = main()