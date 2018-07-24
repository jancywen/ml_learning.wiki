一棵决策树包含一个根结点、若干个内部结点和若干个叶节结点；叶节点对应于决策结果，其他每个结点则对应于一个属性测试；每个结点包含的样本集合根据属性测试的结果被划分到子结点中；根结点包含样本的全集。从根结点到每个叶结点的路径对应了一个判定测试序列。决策树学习的目的是为了产生一颗泛化能力强的决策树。基本流程遵循 “分而治之(divide-and-conquer)” 策略

## 划分选择

### 信息增益

**信息熵** `information entropy` 度量样本集合纯度的一种指标。样本集合 `D` 的信息熵定义为：

![information entropy](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/1_information_entropy.jpg)

ENT(D) 的值越小，则 D 的纯度越高

**信息增益** `information gain` 属性 a 对样本 D 进行划分所获得的 **信息增益** 为：

![information gain](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/2_information_gain.jpg)

一般而言，信息增益越大，则意味着使用属性 a 来划分所获得的 ‘纯度提升’ 越大

信息增益准则对可取值数目较多的属性有所偏好

### 增益率

![gain ration](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/3_gain_ratio.jpg)

其中，

![intrinsic value](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/4_intrinsic_value.jpg)

`IV(a)` 称为属性 `a` 的固有值(`intrinsic value`),属性 `a` 的可能取值数目越多，则 `IV(a)` 的值越大

增益率准则对可取值数目较少的属性有所偏好

### 基尼指数

数据集 `D` 的纯度用基尼值表示为：

![gini](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/5_gini.jpg)

`Gini(D)` 反映了从数据集 `D` 中随机抽取两个样本，其类别标记不一致的概率。 `Gini(D)` 越小，则数据集 `D` 的纯度越高

属性 `a` 的基尼指数定义为：

![gini index](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/6_gini_index.jpg)

**选择使划分后基尼指数最小的属性作为最有划分属性**

## 剪枝处理
对抗 “过拟合”
### 预剪枝 prepruning
在决策树生成过程中，对每个结点在划分前先进行评估，若当前结点的划分不能带来决策树泛化能力的提升，则停止划分并将当前结点标记为叶结点。

预剪枝基于**信息增益准则**。

预剪枝基于“贪心”本质，给预剪枝决策树带来 **欠拟合** 的风险

### 后剪纸 postpruning
先从训练集生成一棵完整的决策树，然后自底向上对非叶结点进行考察，若将该结点对应的子树替换为叶结点能带来决策树泛化能力的提升，则将该子树替换为叶结点。

后剪枝决策树欠拟合的风险很小，泛化能力往往优于预剪枝决策树，但是训练时间开销大

## 连续与缺失值
### 连续值处理
采用连续属性离散化技术，最简单的策略采用 二分法(bi-partition)

给定样本集 D 和连续属性 α，假定 α 在 D 上出现了 n 个不同的取值，将这 些值从小到大进行排序，记为{α<sup>1</sup>, α<sup>1</sup>,...,a<sup>n</sup>}. 基于划分点 t 可将 D 分为于集 D<sup>t</sup><sub>-</sub>和D<sup>t</sup><sub>+</sub>其中 D<sub>t</sub><sup>-</sup> 包含那些在属性α上取值不大于 t 的样本； 时D<sub>t</sub><sup>+</sup>则包含 那些在属性α上取值大于t的样本.显然，对相邻的属性取值α<sub>i</sub>与α<sub>i+l</sub>来说， t在区间[α<sub>i</sub>，α<sub>i+l</sub>) 中取任意值所产生的划分结果相同.因此，对连续属性 α， 我们可考察包含 n-1 个元素的候选划分点集合

![bi-partition](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/7_bi-partition_t.jpg)

然后我们就可以把连续值属性当做离散型属性划分集合

![max_gain_t](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/8_max_gain_t.jpg)

Gain(D，a,t) 是样本集 D 基于划分点 t 二分后的信息增益.于是，我们就可选择使 Gain(D，α，t) 最大化的划分点.

若当前结点划分属性为连续属性，该属性还可作为其后代结点的划分属性.

### 缺失值处理
对于缺失值，我们需解决两个问题: (1) 如何在属性值缺失的情况下进行划分属性选择? (2) 给定划分属性，若样本在该属性上的值缺失，如何对样本进行划分?

给定训练集 D 和属性 α，令 ~D 表示 D 中在属性 α 上没有缺失值的样本子 集.对问题 (1)，显然我们仅可根据 ~D 来判断属性 α 的优劣. 令 ~D<sup>v</sup> 表示 ~D 中在属性 α 上取值为 α<sup>v</sup>的样本子集， ~D<sub>k</sub> 表示 ~D 中属于第 k 类的样本子集， 假定我们为每个样本 x 贼予一个权重 w<sub>x</sub> 并定义 

![9_miss_value](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/9_miss_value_define.jpg)

对属性 α， ρ 表示无缺失值样本所占的比例 

~p<sub>k</sub> 表示无缺失值样本中 第 k 类所占的比例 

~r<sub>v<sub>表示无缺失值样本中在属性 α 上取值 α<sub>v</sub>的样本所占的比例

信息增益推广为：

![10_miss_value](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/10_miss_value.jpg)

式中，

![11_miss_value](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/decision_tree/11_miss_value.jpg)

直观地看，这就是让同一个样本以不同的概率划入到不同的子结点中去.

## 多变量决策树 multivariate decision tree
试图建立一个合适的线性分类器