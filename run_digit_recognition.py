#!/usr/bin/env python3
"""
手写数字识别Web应用
使用训练好的CNN模型进行实时数字识别
"""

from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import io
import base64
import os

# 创建Flask应用
app = Flask(__name__, template_folder='.')

# 定义CNN模型结构（与训练时保持一致）
class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()

        # 第一个卷积块
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)

        # 第二个卷积块
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.25)

        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.dropout3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        # 第一个卷积块
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)

        # 第二个卷积块
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.relu(self.bn5(self.fc1(x)))
        x = self.dropout3(x)
        x = self.fc2(x)
        return x

# 加载训练好的模型
device = torch.device('cpu')
model = DigitCNN().to(device)

# 尝试加载模型文件
model_files = ['final_cnn_model.pth', 'digit_cnn_model.pth', 'optimized_best_model.pth']
model_loaded = False

for model_file in model_files:
    if os.path.exists(model_file):
        try:
            model.load_state_dict(torch.load(model_file, map_location=device))
            print(f"✅ 成功加载模型: {model_file}")
            model_loaded = True
            break
        except Exception as e:
            print(f"❌ 加载模型 {model_file} 失败: {e}")

if not model_loaded:
    print("⚠️  警告: 未找到训练好的模型文件，使用随机初始化的模型")
    print("可用的模型文件:")
    for file in os.listdir('.'):
        if file.endswith('.pth'):
            print(f"  - {file}")

model.eval()

def preprocess_image(image):
    """预处理图像以匹配模型输入格式"""
    # 转换为灰度图
    if image.mode != 'L':
        image = image.convert('L')

    # 调整大小为28x28
    image = image.resize((28, 28), Image.Resampling.LANCZOS)

    # 转换为numpy数组并归一化
    img_array = np.array(image).astype(np.float32) / 255.0

    # 反转颜色（如果背景是白色，数字是黑色）
    # 检查图像的平均亮度来决定是否需要反转
    if np.mean(img_array) > 0.5:
        img_array = 1.0 - img_array

    # 转换为tensor并添加batch和channel维度
    img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)

    return img_tensor

@app.route('/')
def index():
    return app.send_static_file('digit_recognition_web.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 获取上传的图像数据
        if 'image' in request.files:
            image_file = request.files['image']
            image = Image.open(image_file)
        elif 'image_data' in request.form:
            # 处理canvas上传的base64图像
            image_data = request.form['image_data']
            # 移除data URL前缀
            if 'base64,' in image_data:
                image_data = image_data.split('base64,')[1]

            image = Image.open(io.BytesIO(base64.b64decode(image_data)))
        else:
            return jsonify({'error': 'No image provided'}), 400

        # 预处理图像
        processed_image = preprocess_image(image)

        # 进行预测
        with torch.no_grad():
            output = model(processed_image)
            probabilities = F.softmax(output, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()

        # 获取所有类别的概率
        all_probabilities = probabilities[0].tolist()

        result = {
            'prediction': predicted_class,
            'confidence': round(confidence * 100, 2),
            'probabilities': {str(i): round(prob * 100, 2) for i, prob in enumerate(all_probabilities)}
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/status')
def status():
    """检查服务状态"""
    return jsonify({
        'status': 'running',
        'model_loaded': model_loaded,
        'device': str(device)
    })

if __name__ == '__main__':
    print("🚀 启动手写数字识别Web应用...")
    print(f"📱 使用设备: {device}")
    print(f"📊 模型状态: {'已加载' if model_loaded else '未加载'}")
    print("🌐 访问地址: http://localhost:5000")
    print("按 Ctrl+C 停止服务")

    app.run(debug=False, host='0.0.0.0', port=5000)