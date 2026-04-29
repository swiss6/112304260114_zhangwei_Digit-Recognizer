#!/usr/bin/env python3
"""
部署脚本：安装和启动手写数字识别Web应用
"""

import subprocess
import sys
import time
import os

def check_dependencies():
    """检查必要的依赖是否已安装"""
    required_packages = ['flask', 'torch', 'torchvision', 'PIL', 'numpy']
    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} 已安装")
        except ImportError:
            print(f"❌ {package} 未安装")
            missing_packages.append(package)

    return missing_packages

def install_dependencies(missing_packages):
    """安装缺失的依赖"""
    if missing_packages:
        print("\n📦 正在安装缺失的依赖...")
        try:
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install',
                'flask', 'torch', 'torchvision', 'pillow', 'numpy'
            ])
            print("✓ 依赖安装完成")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ 依赖安装失败: {e}")
            return False
    else:
        print("✓ 所有依赖已安装")
        return True

def check_model():
    """检查模型文件是否存在"""
    model_files = ['final_cnn_model.pth', 'digit_cnn_model.pth', 'optimized_best_model.pth']

    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"✅ 找到模型文件: {model_file}")
            return model_file

    print("✗ 未找到模型文件")
    print("可用的模型文件:")
    for file in os.listdir('.'):
        if file.endswith('.pth'):
            print(f"  - {file}")
    return None

def start_flask_app():
    """启动Flask应用"""
    print("\n🚀 正在启动Flask应用...")
    try:
        # 使用subprocess启动应用
        process = subprocess.Popen([
            sys.executable, 'run_digit_recognition.py'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        # 等待几秒检查是否启动成功
        time.sleep(3)

        if process.poll() is None:
            print("✓ Flask应用已成功启动")
            print("🌐 访问地址: http://localhost:5000")
            print("📱 按 Ctrl+C 停止服务")
            return process
        else:
            stdout, stderr = process.communicate()
            print(f"❌ Flask应用启动失败")
            print(f"错误信息: {stderr}")
            return None

    except Exception as e:
        print(f"❌ 启动Flask应用时出错: {e}")
        return None

def main():
    """主函数"""
    print("=" * 50)
    print("手写数字识别Web应用部署脚本")
    print("=" * 50)

    # 检查依赖
    print("\n1️⃣ 检查依赖...")
    missing_packages = check_dependencies()

    # 安装依赖
    if not install_dependencies(missing_packages):
        print("✗ 依赖安装失败，部署中止")
        return False

    # 检查模型
    print("\n2️⃣ 检查模型文件...")
    model_file = check_model()
    if not model_file:
        print("⚠️  警告: 未找到模型文件，将使用随机初始化的模型")

    # 启动应用
    print("\n3️⃣ 启动Web应用...")
    process = start_flask_app()

    if process:
        try:
            # 等待用户中断
            print("\n🎉 部署完成！应用正在运行...")
            process.wait()
        except KeyboardInterrupt:
            print("\n🛑 正在停止应用...")
            process.terminate()
            process.wait()
            print("✓ 应用已停止")
        return True
    else:
        print("✗ 应用启动失败")
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)