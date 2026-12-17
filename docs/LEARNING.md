# 这套代码需要哪些知识

按"你缺什么"排序，不按教科书的顺序。每一层都标了**它在这份仓库里的落点**，
学完就能对着代码验证，不用等把书读完。

```
第 0 层  编程 / 线代 / 微积分 / 概率          ← 你基本都有
第 1 层  数值 ODE + 一点空气动力学            ← 2 天
第 2 层  概率模型：logistic / AUC / 马尔可夫    ← 3 天
第 3 层  图与流：最大流最小割 / Dijkstra / 谱聚类 ← 2 天
第 4 层  强化学习：MDP / 策略梯度 / PPO / 自博弈  ← 1 周（最大的缺口）
第 5 层  神经网络与反向传播（手写，不靠框架）     ← 3 天
第 6 层  工程：Rust 所有权 / 并行 / 确定性        ← 边写边学
```

---

## 第 0 层：你已经有的

| 需要 | 用在哪 | 你的现状 |
|---|---|---|
| 微积分（链式法则） | 反向传播 | 大一水平够用 |
| 线性代数（矩阵乘、特征值） | 岭回归、谱聚类、Softmax | 会算就行，不需要证明 |
| 概率（条件概率、期望、方差） | 一切 | 够用 |
| 编程 | 全部 | 够用 |

**不需要**：实分析、测度论、凸优化理论、偏微分方程理论。
这个项目的数学深度是"工科级"，不是"数学系级"。

---

## 第 1 层：球怎么飞（2 天）

### 最小知识集

1. **常微分方程的数值解**：为什么 RK4 比 Euler 准？局部截断误差和全局误差的阶数。
2. **阻力危机（drag crisis）**：足球的阻力系数在 12–14 m/s 附近从 0.5 掉到 0.2，
   因为边界层从层流转湍流。这就是"电梯球"能突然下坠的物理原因。
3. **马格努斯力**：`F = ½ρ C_L A v²`，`C_L ∝ ωR/v`。方向是 `ω × v`（右手系）。

### 在代码里

| 位置 | 内容 |
|---|---|
| `crates/ballistics/src/aero.rs:27` | `drag_coefficient(speed)` —— 一个 logistic 拟合的阻力危机曲线 |
| `crates/ballistics/src/aero.rs:46` | `acceleration(vel, spin_axis, spin_rate)` —— 阻力 + 马格努斯 + 重力 |
| `crates/ballistics/src/flight.rs:114` | `rk4()` —— 四阶龙格库塔，步长 1 ms |
| `crates/ballistics/src/flight.rs:129` | `simulate()` —— 迭代、找穿门线交点、记录轨迹 |

### 推荐材料

- 数值分析任何一本教材的 "Numerical Solution of ODEs" 一章（Burden & Faires 第 5 章）
- Goff & Carré, *Soccer ball lift coefficients via trajectory analysis*（这篇把实验和模型连起来）
- 想更直观：Grant Prideaux 的足球物理科普文章

### 自测

1. 把 `rk4` 换成 Euler，同样的步长，30 m 射门的落点会差多少？为什么？
2. `drag_coefficient` 里为什么用 `1/(1+exp((v-13.5)/1.1))` 而不是分段常数？
3. 马格努斯力正比于 `|ω|·|v|`，为什么不是 `|ω|·|v|²`？

---
## 第 2 层：概率模型（3 天）

### 最小知识集

1. **logistic 回归**：为什么用 sigmoid？最大似然怎么推出梯度 `Σ(p - y)x`？L2 正则做什么？
2. **AUC**：为什么它不受类别不平衡影响？并列分数怎么处理（平均秩）？
3. **马尔可夫链 / 网格价值**：xT 本质是"在 12×8 网格上解一个线性方程组 `V = P(V) + s`"。
4. **蒙特卡洛/求积**：为什么执行噪声要在 xG 里积分掉，而不是只用期望值？

### 在代码里

| 位置 | 内容 |
|---|---|
| `crates/tactics/src/xt.rs:31` | `XtModel::from_moves` —— 建转移矩阵、Jacobi 迭代 80 次 |
| `crates/tactics/src/passmodel.rs:127` | `Logistic::train` —— 手写梯度下降 |
| `crates/tactics/src/passmodel.rs:155` | `auc` —— 并列平均秩的 Mann-Whitney |
| `crates/rl/src/env.rs` | 15 点 Simpson 求积算"射门在框内"的概率 |

### 推荐材料

- *Introduction to Statistical Learning* 第 4 章（classification），只读 logistic 部分
- Wasserman, *All of Statistics* 第 9–10 章（有 AUC 的统计解释）
- Karun Singh, *Introducing Expected Threat (xT)*（博客，讲清楚网格价值）

### 自测

1. 为什么 xT 的迭代是收敛的？（提示：行随机矩阵的谱半径）
2. 传球模型 AUC 0.821，如果正负样本 1:9 不平衡，直接用准确率会怎样？
3. 为什么"门将的扑救概率"要写成 `1/(1+exp((d-glove)/σ))` 而不是硬阈值？

---

## 第 3 层：图与流（2 天）

### 最小知识集

1. **最大流最小割定理**：网络里最大的"传递量"等于最便宜的一组"切断边"。
2. **Dinic 算法**：BFS 分层 + DFS 增广，为什么是 `O(V²E)`。
3. **Dijkstra**：非负权最短路，稠密图用 O(n²) 反而是最快的。
4. **谱聚类**：拉普拉斯矩阵的前 k 个特征向量 ≈ 图的最优 k 划分。

### 在代码里

| 位置 | 内容 |
|---|---|
| `crates/tactics/src/graph.rs:60` | `max_flow_min_cut` —— Dinic，返回流量与残留图可达集 |
| `crates/tactics/src/graph.rs:120` | `dijkstra` —— 用在"最快的 2 跳推进"上 |
| `crates/tactics/src/formation.rs:7` | `top_eigenvectors` —— 幂迭代 + deflation 算谱聚类 |

### 推荐材料

- CLRS 第 24 章（最短路）、第 26 章（最大流）——你已经学过图论，这里是补充算法细节
- von Luxburg, *A Tutorial on Spectral Clustering*（只读前 3 节）

### 自测

1. 我们的传球网络里，源点是"后场三人组"、汇点是"前场三人组"，为什么最小割会落在
   中场而不是门将？（答案见 README 第 8 节：修好位置名过滤前后完全不同的割边）
2. 为什么"最大流"可以被解释成"这套阵容每分钟能稳定输送多少脚球"？

---

## 第 4 层：强化学习（1 周，最大的缺口）

### 最小知识集

1. **MDP**：状态、动作、转移、奖励、折扣、策略、值函数。
2. **策略梯度**：`∇J = E[∇log π(a|s) · A(s,a)]`，为什么是"用优势当权重"。
3. **Actor-Critic**：值函数当基线，方差为什么降下来。
4. **GAE**：`λ` 在偏差和方差之间的连续插值。
5. **PPO**：clip 目标在防什么（策略更新过猛导致的崩塌）。
6. **自博弈 + 课程学习**：对手池、PFSP、ELO、为什么课程要从简单场景开始。
7. **奖励塑形**：势函数塑形（Ng et al. 1999）为什么不改变最优策略；
   非零和塑形为什么会诱导"永远不碰球"。

### 在代码里

| 位置 | 内容 |
|---|---|
| `crates/rl/src/ppo.rs:51` | `gae()` —— 反向累积优势 |
| `crates/rl/src/ppo.rs:104` | `train_epochs()` —— clip 目标 + 熵项 + 价值损失 |
| `crates/rl/src/env.rs` | 观测 50 维、动作 25 个、掩码、旋转不变 |
| `crates/rl/src/pool.rs` | 对手池、PFSP 采样权重、ELO |
| `crates/rl/src/lib.rs` | 课程（full / ft）、势函数塑形、λ 退火 |

### 推荐材料

- Sutton & Barto, *RL: An Introduction* 第 13 章（策略梯度）——只读这一章就够起步
- OpenAI Spinning Up, *TRPO/PPO* 那篇 + *Deep RL: PPO* 的代码
- *The 32 Implementation Details of PPO*（博客，全是坑）
- 自博弈：AlphaZero 论文的 "self-play" 小节

### 自测

1. 为什么 GAE 里 `λ=0` 变成单步 TD、`λ=1` 变成蒙特卡洛？
2. PPO 的 clip 如果不加，策略会在第几次更新后崩掉？为什么？
3. 我们的 1v1 里，为什么"固定熵系数 0.05"会让策略越来越随机？（实测熵 2.72→2.95）
4. 为什么自博弈的胜率应该收敛到 50% 附近？偏离意味着什么？

---

## 第 5 层：神经网络 + 反向传播（3 天）

这个项目**没有用 PyTorch**，MLP 和反向传播是手写的（`crates/rl/src/nn.rs`，约 300 行），
因为它要嵌在 Rust 训练循环里、并且要求逐位可复现。

### 最小知识集

1. 两层 MLP 的前向：`h1 = tanh(W1x + b1)`，`h2 = tanh(W2h1 + b2)`，policy 头 + value 头。
2. 反向传播：每个运算符的局部导数（矩阵乘、tanh、softmax+交叉熵）。
3. **softmax 的梯度**：`∂L/∂z = p - onehot(a)`（交叉熵）；熵正则项的梯度是 `c·p·(ln p + H)`。
4. Adam：一阶/二阶矩估计、偏差修正、全局梯度裁剪。

### 在代码里

| 位置 | 内容 |
|---|---|
| `crates/rl/src/nn.rs:57` | `forward` —— 存下中间激活供反向用 |
| `crates/rl/src/nn.rs:95` | `backward` —— 手推的链式法则 |
| `crates/rl/src/nn.rs:227` | `Adam` |
| `crates/rl/src/nn.rs:251` | `Adam::step` —— 偏差修正 + 裁剪 |

### 推荐材料

- Karpathy 的 *micrograd*（2 小时视频，把一个自动求导引擎从零写出来）
- CS231n 的 "Backpropagation" 笔记
- 3Blue1Brown 的反向传播系列（建立直觉）

### 自测

1. `backward` 里 `h1` 的梯度为什么要乘 `(1 - h1²)`？如果换成 ReLU 呢？
2. 为什么 policy 头的梯度可以从 `dlogits` 直接算出来，不需要穿过 softmax 的 Jacobian？
3. 全局梯度裁剪（clip=0.5）防的是什么？

---

## 第 6 层：工程（边写边学）

| 需要 | 用在哪 | 提示 |
|---|---|---|
| Rust 所有权/借用 | 全部 | 我们的 `Engine::step` 里就有借用冲突的经典解法 |
| `std::thread::scope` + 分块 | `shotopt::scan`、`rl::run` | 比 rayon 更可控的并行 |
| 确定性 | `det` 子命令 | 用 xoshiro256**，禁 HashMap 迭代顺序，浮点累加顺序固定 |
| SoA 布局 | `crates/sim/src/world.rs` | 22 人 × 位置/速度定长数组，缓存友好 |
| 手写 SVG | `crates/viz`、`web/` | 不引图形库，所有图都是字符串拼出来的 |

---

## 建议顺序（12 天）

| 天 | 内容 | 验收 |
|---|---|---|
| 1–2 | 第 1 层（数值 ODE + 空气动力学） | 改 `rk4` 的步长，解释落点变化 |
| 3–5 | 第 2 层（logistic / AUC / 马尔可夫） | 能推导 logistic 的梯度公式 |
| 6–7 | 第 3 层（最大流最小割） | 手算一个小网络的割边 |
| 8–11 | 第 4 层（PPO） | 能说出 GAE 和 clip 各自在防什么 |
| 12 | 第 5 层（反向传播） | 读完 `nn.rs` 并解释每一行 |

**更快的捷径**（如果你只有 3 天）：只学 **PPO**（第 4 层的 1、2、5、7 条）+
**logistic/AUC**（第 2 层 1、2 条）。这两块覆盖了代码里 90% 的"看不懂"。

---

## 回来之后我继续做什么

1v1 已经到顶了（过人率 55–68%，评测 8 胜 4 平 0 负）。下一步是 **2v2**：
加一个接应点，看"二过一"会不会自己出现。代码上只需要换掉 `reset_final_third`
的摆位，再加一个队友（`0..7` 的方向动作已经支持）。

模型权重在 `out/p4_ft4.json`，随时可以拿它当 2v2 的初始化。
