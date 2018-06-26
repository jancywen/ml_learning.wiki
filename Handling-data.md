以加利福尼亚房价数据为例 （详细代码可以参考[Housing.py](https://github.com/jancywen/ml_learning/blob/master/Housing/Housing.py)）

# 一，读取数据

`housing = pd.read_csv(csv_path)`

# 二，查看数据的基本信息
a、可以用head() 方法查看数据前五行

`housing.head()`

b、可以用info() 方法快速查看数据描述 数据的总行数，以及每个属性的类型和非空值的数量

`housing.info()`

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 20640 entries, 0 to 20639
    Data columns (total 10 columns):
    longitude             20640 non-null float64
    latitude              20640 non-null float64
    housing_median_age    20640 non-null float64
    total_rooms           20640 non-null float64
    total_bedrooms        20433 non-null float64
    population            20640 non-null float64
    households            20640 non-null float64
    median_income         20640 non-null float64
    median_house_value    20640 non-null float64
    ocean_proximity       20640 non-null object
    dtypes: float64(9), object(1)
    memory usage: 1.6+ MB

该数据集合一共有20640个样本，其中 total_bedrooms属性只有20433个非空值。除了ocean_proximity属性为object类型外，其余属性均为数值类型，可以利用value_counts()方法查看object类型的所有值及每个值有几个样本

`housing['ocean_proximity'].value_counts()`

    <1H OCEAN     9136
    INLAND        6551
    NEAR OCEAN    2658
    NEAR BAY      2290
    ISLAND           5
    Name: ocean_proximity, dtype: int64`

c、用descirbe()查看数值属性的总结 count：非空行数；mean：平均数；std：标准偏差（方差的算术平方根）；min、25%、50%、75%、max

`housing.describe()`

# 三、清理数据
1、dropna()：删除属性为空的实例

    housing.dropna(subset=["total_bedroms"])

2、drop()：删除整个属性

    housing.drop("total_bedrooms", axis=1)

3、fillna()：采用其他值填充

    median = housing["total_bedrooms"].median()
    housing["total_bedrooms"].fillna(median)
注意：如果采用第三种方法，你需要在训练集中计算平均值，填充训练集中的空值；测试集中的空值也得用次平均值填充，在运行此模型后遇到的新样本时也得用此平均值填充空值

4、Imputer

    from sklearn.preprocessing import Imputer
    imputer = Imputer(strategy="median")
因为median只能适用于数值属性，所以要拷贝一份没有 `ocean_proximity` 属性的数据

    housing_num = housing.drop("ocean_proximity", axis=1)
    
    imputer.fit(housing_num)
计算每个属性的中值并将结果存储在它的 `statistics_` 实例变量中。

    X = imputer.transform(housing_num)
X的类型是`Numpy array`，可以用 `pd.DataFrame()` 方法转换类型

    housing_tr = pd.DataFrame(X, columns=housing_num.columns)

# 四、处理文本和类别属性
1、LabelEncoder 将 `text categories` 转换成 `integer categories`

    from sklearn.preprocessing import LabelEncoder
    encoder = LabelEncoder()
    housing_cat = housing["ocean_proximity"]
    housing_cat_encoded = encoder.fit_transform(housing_cat) 
    housing_cat_encoded

    array([1, 1, 4, ..., 1, 0, 3])
使用`classes_ `属性查看编码器学到的映射

    print(encoder.classes_)

    ['<1H OCEAN' 'INLAND' 'ISLAND' 'NEAR BAY' 'NEAR OCEAN']

2、OneHotEncoder 将 `integer categories` 转换为 `one-hot` 向量（housing_cat_encoded是一维向量，需要转换一下）

    >>> from sklearn.preprocessing import OneHotEncoder
    >>> encoder = OneHotEncoder()
    >>> housing_cat_1hot = encoder.fit_transform(housing_cat_encoded.reshape(-1,1))
    >>> housing_cat_1hot
    <16513x5 sparse matrix of type '<class 'numpy.float64'>'
              with 16513 stored elements in Compressed Sparse Row format>

    >>> housing_cat_1hot.toarray()
    array([[ 0., 1., 0., 0., 0.],
           [ 0., 1., 0., 0., 0.],
           [ 0., 0., 0., 0., 1.]
           ...
3、LabelBinarizer 直接将 `text categories` 转换成 `one-hot` 向量

    >>> from sklearn.preprocessing import LabelBinarizer
    >>> encoder = LabelBinarizer()
    >>> housing_cat_1hot = encoder.fit_transform(housing_cat)
    >>> housing_cat_1hot
    array([[0, 1, 0, 0, 0],
           [0, 1, 0, 0, 0],
           [0, 0, 0, 0, 1],
           ...,
           [0, 1, 0, 0, 0],
           [1, 0, 0, 0, 0],
           [0, 0, 0, 1, 0]])

# 五、特征缩放
1、Min-max scaling：移动、重新缩放值，最终值位于 0~1 区间；减去最小值，除以最大值减去最小值

    from sklearn.preprocessing import Imputer
    imputer = Imputer(strategy='median')
    housing_num = housing.drop("ocean_proximity", axis=1)
    imputer.fit(housing_num)
    X = imputer.transform(housing_num)

    from sklearn.preprocessing import MinMaxScaler
    min_max_scaled_X = MinMaxScaler().fit_transform(X)
    print(min_max_scaled_X[0])

2、StandardScaler：均值：0，方差：1。减去均值，除以方差；**对异常值不敏感**

    from sklearn.preprocessing import StandardScaler
    standar_scaled_X = StandardScaler().fit_transform(X)
    print(standar_scaled_X[0])
**与所有转换一样，重要的是只将标量应用于训练数据，而不是整个数据集(包括测试集)。只有这样，您才能使用它们来转换训练集和测试集(以及新数据)。**

