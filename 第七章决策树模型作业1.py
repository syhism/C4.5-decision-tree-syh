# 导入相关模块
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
from sklearn.datasets import load_iris
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 读取鸢尾花数据集
iris = load_iris()

# 提取数据集中山鸢尾和杂色鸢尾的样本：前 100 条样本
y = iris.target[0:100]
# 将类别标记为 +1 和 -1
y = np.where(y == 0, -1, +1)
# 提取数据集中花萼的长度和宽度两个属性
X = iris.data[0:100, :2]

# 自定义图片颜料池
cmap_light = ListedColormap(["#FFAAAA", "#AAFFAA"])
cmap_bold = ListedColormap(["#FF0000", "#00FF00"])

# 创建感知机模型
Percep_model = Perceptron(eta0=0.2, max_iter=100)
Percep_model.fit(X, y)
Perceptron()
Percep_model.score(X, y)

# 绘制网格，生成测试点
h = 0.02
X_min, X_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(X_min, X_max, h),
                     np.arange(y_min, y_max, h))

# 用训练所得感知机分类器预测测试点
z = Percep_model.predict(np.c_[xx.ravel(), yy.ravel()])
z = z.reshape(xx.shape)

# 绘制预测效果图
plt.figure()
plt.pcolormesh(xx, yy, z, cmap = cmap_light)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap = cmap_bold)
plt.xlim(xx.min(), xx.max())
plt.ylim(yy.min(), yy.max())
plt.title("Perceptron_Classifier_for_Iris")
plt.show()