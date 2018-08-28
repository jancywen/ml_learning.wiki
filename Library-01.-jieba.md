结巴中文分词

### 安装
直接用 conda install jieba 安装报错，是因为anaconda 只能安装python的官方包，请参照：[Anaconda安装jieba、wordcloud等第三方库](https://blog.csdn.net/zhaohaibo_/article/details/79253740)

## 主要功能
### 分词
`cut` 三种模式： 精准模式，全模式，关闭隐马尔科夫模式

`cut` 和 `cut_for_search` 返回的是 `generator`

`lcut`、`lcut_for_search` 返回 分词 `list`

### 自定义词典
加载自定义词典 `load_userdict(file_name)`

词典格式和 `dict.txt` 一样，一个词占一行；每一行分三部分：词语、词频（可省略）、词性（可省略），用空格隔开，顺序不可颠倒。file_name 若为路径或二进制方式打开的文件，则文件必须为 `UTF-8` 编码。

### 调整字典
* 使用 `add_word(word, freq=None, tag=None)` 和 `del_word(word)` 可在程序中动态修改词典。
* 使用 `suggest_freq(segment, tune=True)` 可调节单个词语的词频，使其能（或不能）被分出来。

### 关键词提取
* 基于 TF-IDF 算法的关键字提取


[了解更多](https://github.com/fxsjy/jieba)