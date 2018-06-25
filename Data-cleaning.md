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
