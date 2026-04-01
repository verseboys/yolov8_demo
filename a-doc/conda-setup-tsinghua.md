# Conda 环境安装与清华源配置

## 1. 创建并激活环境

```bash
conda create -n yolov8_demo python=3.10 -y
conda activate yolov8_demo
```

## 2. 配置清华源（Conda）

```bash
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
conda config --set show_channel_urls yes
```

## 3. 配置清华源（pip）

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

## 4. 安装项目依赖

在项目根目录执行：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 5. 验证

```bash
python -V
pip -V
conda info
```

