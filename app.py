from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)

# 定义CNN模型结构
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

# 尝试加载不同的模型文件
try:
    model.load_state_dict(torch.load('final_cnn_model.pth', map_location=device))
    print("成功加载final_cnn_model.pth")
except:
    try:
        model.load_state_dict(torch.load('digit_cnn_model.pth', map_location=device))
        print("成功加载digit_cnn_model.pth")
    except:
        print("未找到训练好的模型文件，使用随机初始化的模型")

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
    img_array = 1.0 - img_array

    # 转换为tensor并添加batch和channel维度
    img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)

    return img_tensor

@app.route('/')
def index():
    return render_template('index.html')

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

if __name__ == '__main__':
    print("启动手写数字识别Web应用...")
    app.run(debug=True, host='0.0.0.0', port=5000)