# -*- coding: utf-8 -*-


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
plt.style.use('seaborn-ticks')
from sklearn import tree
from sklearn.model_selection import train_test_split
import graphviz
from math import log
import operator

# 载入数据
Dataset = pd.read_csv("penguins_size.csv")

# 观察数据并去掉具有缺失值的样本
Dataset.head()
Dataset.count()
print(Dataset.isnull().sum())
Dataset = Dataset.dropna()

# 变量因子化
Dataset['species'] = Dataset['species'].map({'Adelie': 0, 'Chinstrap': 1, 'Gentoo': 2 })
Dataset['island'] = Dataset['island'].map({'Torgersen': 0,'Biscoe': 1,'Dream': 2})
Dataset['sex'] = Dataset['sex'].map({'MALE': 0,'FEMALE': 1})
print(Dataset.isnull().sum())
Dataset.head()
Dataset =   Dataset.dropna()

# 划分训练集和测试集，其中训练集占 75%，测试集 25%
y = Dataset[['species']]
X = Dataset.drop('species',axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)

# 创建决策树模型并训练
Features = ['Island' ,'Culmen-Length' ,'Culmen-Depth', 'Flipper-Length','Body-Mass', 'Sex']
dtree = tree.DecisionTreeClassifier(max_depth = 5)  ##设定最大的深度
dtree.fit(X_train, y_train)  ##训练

#决策树可视化
dot_data = \
    tree.export_graphviz(
        dtree,
        out_file = None,
        feature_names = Features,
        class_names=['Adelie','Chinstrap','Gentoo'],
        filled = True,
        impurity = False,
        rounded = True)

graph = graphviz.Source(dot_data)
graph.format='png'
graph.render('dtree')


