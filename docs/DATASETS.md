# 数据准备与清洗

数据文件需自行准备，源码仓库不包含数据。默认根目录为仓库旁边的 `../raw dataset`，或通过常规入口／攻击超参入口的 `--data_root` 指定。数据集文件夹名称及大小写必须与配置一致。

## 原始文件

| 命令名称 | 根目录下的文件 | 交互读取约定 |
|---|---|---|
| `flickr` | `flickr/flickr.rating`、`flickr/flickr.links` | 复用项目 Flickr 文本读取规则，不施加评分阈值 |
| `ciaodvd` | `ciaodvd/movie-ratings.txt`、`ciaodvd/trusts.txt` | 电影评分 CSV 第 1、2、5 列为用户、电影、评分；最高评分去重后保留评分 ≥4 |
| `gowalla` | `gowalla/checkins.txt`、`gowalla/socialRelations.txt` | CAPRI 处理版本，用户—地点签到去重为二值交互 |
| `ciao` | `ciao/rating.mat`、`ciao/trustnetwork.mat` | MAT 键 `rating`／`trustnetwork`；评分矩阵第 1、2、4 列为用户、物品、评分，保留评分 ≥4 |
| `epinions` | `epinions/rating.mat`、`epinions/trustnetwork.mat` | MAT 列和评分阈值同 Ciao |
| `yelp` | `yelp/yelp.train.rating`、`yelp/yelp.val.rating`、`yelp/yelp.test.rating`、`yelp/yelp.links` | 合并提供的三份交互后，按项目 seed 重新划分，不直接沿用文件名的划分 |
| `lastfm` | `lastfm/lastfm.inter`、`lastfm/lastfm.net` | 已准备的项目文本版本，隐式交互，不施加评分阈值 |
| `delicious` | `delicious/user_taggedbookmarks.dat`、`delicious/user_contacts.dat` | 前两列用户／网页；多标签导致的重复收藏去重，每条交互权重为 1 |
| `douban_movie` | `doubanMovie/user_movie.dat`、`doubanMovie/user_user.dat` | 前三列用户／电影／评分；最高评分去重后保留评分 ≥4 |
| `douban_book` | `doubanBook/user_book.dat`、`doubanBook/user_user.dat` | 前三列用户／书籍／评分；最高评分去重后保留评分 ≥4 |

CiaoDVD 的 `review-ratings.txt` 是评论有用性评分，不参与推荐交互。Delicious 的第三列是标签 ID，不是评分。Gowalla 使用 [CAPRI 的公开处理版本](https://github.com/CapriRecSys/CAPRI/tree/main/Data/Gowalla)，不能将其他同名数据版本直接当作相同输入。

## 共同处理规则

1. 社交关系删除自环，规范为无向用户对并去重。
2. 推荐交互限定在完整社交图的用户范围内；按各数据集约定读取、去重并应用评分阈值。
3. 反复移除交互数不足 3 的用户、物品及对应交互，直至交互集合稳定。没有保留交互的社交用户及其真实社交边仍保留在模型和攻击空间中。
4. 为用户和物品建立零起始 ID 映射。对每名有保留交互的用户，按 seed 随机留出两个不同物品，分别作推荐验证和测试，其余用于推荐训练。
5. 从原始真实无向社交边按 seed 构建攻击者 observed 图及隐藏验证／测试划分。默认 observed 比例为 10%。推荐训练图的防御修改不改变真实攻击标签。

显式评分数据的预处理交互文件保留原评分；传播图和损失如何使用边权由具体目标／影子训练协议决定，不能把预处理评分等同于所有模型的训练权重。

## 重点数据集的已核对规模

| 数据集 | 模型用户 | 有交互用户 | 物品 | 清洗后交互 | 无向社交边 |
|---|---:|---:|---:|---:|---:|
| CiaoDVD | 4,658 | 1,059 | 2,105 | 13,393 | 33,116 |
| Delicious | 1,861 | 1,492 | 5,464 | 22,017 | 7,664 |
| Douban-Movie | 3,142 | 2,676 | 6,114 | 266,559 | 3,061 |
| Douban-Book | 12,748 | 11,175 | 21,706 | 590,236 | 84,571 |

上述数字对应已核对的文件内容和当前清洗规则；运行时以预处理统计与原始文件 SHA-256 为准，不强行让其他版本的数据匹配这些数字。

## 缓存和容量要求

共享缓存身份绑定数据文件内容、解析／清洗语义、seed、划分和候选协议；单纯更换数据根目录不会改变共享数据签名。缓存的文件清单、模型版本和来源审计仍须通过，历史配置和运行产物不应手工改写。

推荐质量采用固定 1 个正例和 999 个负例，需要足够的合法候选。`item_replacement` 全目录窗口为每用户最多 5000 个训练历史外物品，包含原 Top-50；不足 5000 时使用实际长度，至少须能构造 Top-50。新学生只使用原始列表，不再要求训练增强的 Top-1000 候选池。固定 1+999 评价自身的容量要求仍保留。
