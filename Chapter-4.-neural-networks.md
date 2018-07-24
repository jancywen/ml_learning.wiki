## M-P 神经元模型

![5.1_m_p](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.1_M_P.jpg)

阈值 𝜃

权重 𝑤

激活函数 

1. 阶跃函数(sgn)
2. S函数(sigmoid)

![5.2_activation_function](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.2_activation_function.jpg)

把许多个这样的神经元按-定的层次结构连接起来，就得到了**神经网络**

## 感知机和多层网络
### 感知机(`Perceptron`)
感知机由两层神经元构成，输入层接收外界输入信号后传递给输出层，输出层是M-P神经元(亦称为“阈值逻辑单元(`threshold log unit`)”)。

**多层前馈神经网络**(`multi-layer feedforward neural networks`)：每层神经元与下一层神经元全互连，神经元之间不存在同层连接，也不存在跨层连接，输入层神经元接收外界输入，隐层与输出层神经元对信号进行加工，最终结果由输出层神经元输出。换言之，输入层神经元仅是接受输入，不进行函数处理，隐层与输出层包含功能神经元。

**两层网络** 亦称为 **单隐层网络**，只要包含隐层，亦可称为**多层网络**

神经网络学习的过程，就死根据训练数据来调整神经元之间的“连接权”(connection weight)以及每个功能神经元的阈值

## BP 
`error BackPropagation` 误差逆传播
### BP标准算法
给定训练集 D = {(𝒙<sub>1</sub>, 𝒚<sub>1</sub>), (𝒙<sub>2</sub>, 𝒚<sub>2</sub>),..., (𝒙<sub>𝑚</sub>, 𝒚<sub>𝑚</sub>)},𝒙<sub>𝑖</sub> ∊ ℝ<sup>𝑑</sup>，𝒚<sub>𝑖</sub> ∊ ℝ<sup>𝑙</sup> 即输入示例由 𝑑 个属性描述，输出 𝑙 维实值向量.下图给出了一个拥有 𝑑 个输入神经元、 𝑙 个输出神经元、 𝑞 个隐层神经元的多层前馈网络结构，其中输出层第 𝑗 个神经元的阀值 用。𝜃<sub>𝑗</sub> 表示，隐层第 ℎ 个神经元的阔值用 𝛾<sub>ℎ</sub> 表示.输入层第 𝑖 个神经元与隐层第 ℎ 个神经元之间的连接权为 𝑣<sub>𝑖ℎ</sub>，隐层第 ℎ 个神经元与输出层第 𝑗 个神经元之间 的连接权为 𝑤<sub>ℎ𝑗</sub>. 记隐层第 ℎ 个神经元接收到的输入为𝛼<sub>ℎ</sub> = ∑<sup>𝑑</sup><sub>𝑖=1</sub>𝑣<sub>𝑖ℎ</sub>𝑥<sub>𝑖</sub>， 输出 层第 𝑗 个神经元接收到的输入为 𝛽<sub>𝑗</sub> = ∑<sup>𝑞</sup><sub>ℎ=1</sub>𝑤<sub>ℎ𝑗</sub>𝑏<sub>ℎ</sub>， 其中 𝑏<sub>ℎ</sub> 为隐层第 ℎ 个神经元的输。假设隐层和输出层神经元都使用Sigmoid函数

![5.3](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.3_BP_network.jpg)

对训练样例 (𝒙<sub>𝑘</sub>, 𝒚<sub>𝑘</sub>) ,假定神经网络的输出为 ŷ<sub>𝑘</sub> = (ŷ<sup>𝑘</sup><sub>1</sub>, ŷ<sup>𝑘</sup><sub>1</sub>, ..., ŷ<sup>𝑘</sup><sub>𝑙</sub>),即

![5.4](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.4.jpg)

则网络在 (𝒙<sub>𝑘</sub>, 𝒚<sub>𝑘</sub>) 上的均方误差为

![5.5](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.5.jpg)

BP算法基于梯度下降(gradient descent)策略， 以目标的负梯度方向对参数进行调整. 对误差E<sub>𝑘</sub>，给定学习率 𝜂，有

![5.6](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.6.jpg)

进一步化解可得：

![5.7](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.7.jpg)

其中，

![5.8](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.8.jpg)

学习本 𝜂 ∊ (0， 1) 控制着算法每一轮迭代中的更新步长， 若太大则容易振荡，太小则收敛速度又会过慢。还可以精细调解

BP算法的目标是最小化训练集 D 上的积累误差

![5.9](https://github.com/jancywen/roo/tree/master/ml_algorithm_image/neural_networks/5.9_em.jpg)

### 标准 BP 算法和累计 BP 算法异同

一般来说，标准 BP 算法每次更新只针对单个样例，参数更新得非常频繁，而且对不同样例进行更新的效果可能出现"抵消"现象。因此，为了达到同样的累积误差极小点，标准 BP 算法往往需进行更多次数的法代。累积 BP 算法直接针对累积误差最小化，它在卖取整个训练集 D 一遍后才对参数进行更新， 其参数更新的频率低得多.但在很多任务中，累积误差下降到一定程度之后，进一步下降会非常缓慢，这时标准 BP 往往会更快获得较好的解，尤其是在训练集 D 非常大时更明显.

### 如何避免 BP 神经网络过拟合

一种策略是"早停" (early stopping): 将数据分成训练集和验证集，训练集用来计算梯度、更新连接权和阔值。验证集用来估计误差，若训练集误差降低但验证集误差升高，则停止训练，同时返回具有最小验证集误差的连接权和阈值. 

第二种策略是"正则化" (regularization)，其基本思想是在误差目标函数中增加一个用于描述网络复杂度的部分。

## 常见神经网络
### RBF网络

### ART网络
### SOM网络
### 级联相关网络
### Elman网络
### Boltzmann机
## 深度学习