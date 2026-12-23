# TrajCast 几何／运动学预训练与石英 MD 微调：公式、骨干改造与实验设置

日期：2026-12-23。本文描述已实现并实际运行的 **C/P/Q 与瞬时导数预训练**，对应代码提交 [`6019ca5`](https://github.com/KrisZhang0416/trajcast/commit/6019ca5c5c385e4c7cc53c63a54f7068c34025e9)。后文配置以正式运行参数为准，历史试跑配置单独说明。

当前方法的两个阶段为：

$$
\underbrace{(Z,R_0,U,H)\xrightarrow{B_{\theta}}h_i
\xrightarrow{\text{几何读出头}}(C,P,Q,\dot C,\dot P,\dot Q)_{i,a}(t_k)}_{\text{MP20 自监督预训练}}
\quad\longrightarrow\quad
\underbrace{(Z,R,v,H)\xrightarrow{B_{\theta'}}h_i
\xrightarrow{\text{新 MD 读出头＋守恒投影}}(\Delta r_i,v_i^+)}_{\text{石英 MD 监督微调}}.
$$

预训练标签从晶体几何和随机速度构造；MD 微调标签来自发布的真实 MD 输入／输出对。当前预训练不使用能量、力或受力积分生成的未来轨迹。

## 1. 符号与模型输入

| 符号 | 定义 |
|---|---|
| $Z=(z_i)$、$R=(\mathbf r_i)$、$H$ | 原子序数、坐标、周期晶胞；晶胞基矢按行排列 |
| $U=(\mathbf u_i)$ | 预训练采样的随机速度，单位 Å/fs |
| $v=(\mathbf v_i)$ | MD 数据给出的输入速度，单位 Å/fs |
| $i,j$；$a$ | 中心／邻居原子索引；被查询的邻居元素种类 |
| $\mathbf n\in\mathbb Z^3$ | 周期镜像平移索引 |
| $\mathcal S(G)$、$S_G$ | 当前结构中出现的元素集合及其大小 |
| $X$、$Y$ | MP20 训练结构比例；石英训练输入／输出对比例 |
| $\tau$ | 额外监督时刻数量；$\tau=0$ 为单时刻，$\tau=2$ 为三个时刻 |
| $\delta t_{\rm pre}=5$ fs | 预训练伪轨迹的时间间隔 |
| $\Delta t_{\rm MD}=30$ fs | 当前石英 MD 预测间隔，与预训练时间间隔不同 |

网络输入包括元素、初始坐标、初始速度、晶胞和由初始构型建立的 PBC 图。未来坐标只用于构造标签，不输入骨干。

### 1.1 随机速度

对每个显式原子先独立采样：

$$
\boldsymbol\xi_i\sim\mathcal N(0,I_3),\qquad
\widetilde{\mathbf u}_i=\sqrt{\frac{c_B T}{m_i}}\,\boldsymbol\xi_i,
\qquad c_B=8.314462618\times10^{-7}.
$$

这里 $m_i$ 使用 amu，$T$ 使用 K，$c_B$ 的单位为 amu·Å²/(fs²·K)。随后扣除质量加权质心速度：

$$
M=\sum_i m_i,\qquad
\mathbf u_i=\widetilde{\mathbf u}_i-
\frac{1}{M}\sum_jm_j\widetilde{\mathbf u}_j,
\qquad \sum_i m_i\mathbf u_i=0.
$$

当前 $T=300$ K。速度不以真实 MD 速度为均值；MP20 本阶段只需要静态结构。训练每个结构、每轮采样 4 次速度，验证每个结构使用 1 次固定采样。随机种子由模型 seed、结构 ID、epoch 和 draw 共同确定，因此相同结构在相同 seed/epoch/draw 下跨 $X$ 比例得到相同速度。

## 2. 预训练的六组监督量

### 2.1 周期边、距离和径向权重

对满足截断条件的周期边 $e=(i,j,\mathbf n)$，定义：

$$
\mathbf d_e=\mathbf r_j-\mathbf r_i+\mathbf nH,\qquad
r_e=\lVert\mathbf d_e\rVert_2,\qquad
\mathbf e_e=\frac{\mathbf d_e}{r_e}.
$$

邻居集合包含截断内的周期镜像；它不等同于只保留一个最近镜像。排除 $i=j,\mathbf n=0$ 的零长度自环。当前 $r_c=5$ Å、$\sigma=2.5$ Å：

$$
f_c(r)=\begin{cases}
\frac12\left[1+\cos\left(\frac{\pi r}{r_c}\right)\right],&r<r_c,\\
0,&r\ge r_c,
\end{cases}
\qquad
w(r)=\exp\left(-\frac{r^2}{2\sigma^2}\right)f_c(r).
$$

标签的余弦截断与骨干径向编码使用的 polynomial cutoff 是两个不同模块。

### 2.2 C：按邻居元素分组的加权配位量

令 $\mathcal E_{i,a}$ 为中心 $i$、邻居元素为 $a$ 的周期边集合：

$$
C_{i,a}=\sum_{e\in\mathcal E_{i,a}}w(r_e).
$$

$C$ 是平滑的局部邻居密度／配位统计，具有 **1 个标量分量，irrep 为 $0e$**。由于使用平滑权重，它通常不是整数配位数。

### 2.3 P：局部方向的一阶矩

$$
\mathbf P_{i,a}=\sum_{e\in\mathcal E_{i,a}}w(r_e)\mathbf e_e.
$$

$\mathbf P$ 描述邻居方向分布的一阶不对称性，具有 **3 个向量分量，irrep 为 $1o$**。方向相互抵消时，即使 $C$ 很大，$\mathbf P$ 仍可接近零。

### 2.4 Q：方向分布的无迹对称二阶矩

先构造 Cartesian 张量：

$$
\mathsf Q_{i,a}=\sum_{e\in\mathcal E_{i,a}}w(r_e)
\left(\mathbf e_e\mathbf e_e^\mathsf T-\frac13I_3\right).
$$

它满足 $\mathsf Q^\mathsf T=\mathsf Q$、$\operatorname{tr}\mathsf Q=0$，因此有 5 个独立自由度。实际训练使用 e3nn 的实 $\ell=2$ 基：

$$
\mathbf Q_{i,a}=\mathcal B(\mathsf Q_{i,a})\in\mathbb R^5.
$$

$\mathcal B$ 对应 `CartesianTensor("ij=ji")` 的 $2e$ 部分。**这 5 个分量不是任意挑出的 5 个 Cartesian 矩阵元素**。$Q$ 描述二阶方向各向异性，irrep 为 $2e$。

对于旋转 $A$，三个原始几何量分别满足：

$$
C\mapsto C,\qquad \mathbf P\mapsto A\mathbf P,\qquad
\mathsf Q\mapsto A\mathsf QA^\mathsf T.
$$

### 2.5 瞬时导数：几何量沿随机速度方向的变化率

给定恒定晶胞和随机速度，定义相对速度及边几何导数：

$$
\mathbf u_e=\mathbf u_j-\mathbf u_i,\qquad
\dot r_e=\mathbf e_e^\mathsf T\mathbf u_e,\qquad
\dot{\mathbf e}_e=\frac{\mathbf u_e-\mathbf e_e\dot r_e}{r_e}.
$$

对 $r<r_c$：

$$
f_c'(r)=-\frac{\pi}{2r_c}\sin\left(\frac{\pi r}{r_c}\right),\qquad
w'(r)=\exp\left(-\frac{r^2}{2\sigma^2}\right)
\left[f_c'(r)-\frac{r}{\sigma^2}f_c(r)\right],\qquad
\dot w_e=w'(r_e)\dot r_e.
$$

于是：

$$
\dot C_{i,a}=\sum_{e\in\mathcal E_{i,a}}\dot w_e,
$$

$$
\dot{\mathbf P}_{i,a}=\sum_{e\in\mathcal E_{i,a}}
\left(\dot w_e\mathbf e_e+w_e\dot{\mathbf e}_e\right),
$$

$$
\dot{\mathsf Q}_{i,a}=\sum_{e\in\mathcal E_{i,a}}
\left[
\dot w_e\left(\mathbf e_e\mathbf e_e^\mathsf T-\frac13I_3\right)
+w_e\left(\dot{\mathbf e}_e\mathbf e_e^\mathsf T+
\mathbf e_e\dot{\mathbf e}_e^\mathsf T\right)
\right],\qquad
\dot{\mathbf Q}_{i,a}=\mathcal B(\dot{\mathsf Q}_{i,a}).
$$

对于几何函数 $F$，可以统一写成方向导数：

$$
\dot F(R;U)=D_UF(R)=J_RF(R)\,\operatorname{vec}(U).
$$

这里的 JVP 是**解析构造的监督标签**。网络对静态量和导数量分别读出；当前实现没有对网络预测的 $\widehat C,\widehat P,\widehat Q$ 再做一次自动微分来强制得到预测导数。

同一结构在不同随机速度下具有相同的静态 C/P/Q；导数标签随速度方向改变。因此同一骨干同时接受静态结构信息与局部运动方向信息的监督。

### 2.6 标签维度与单位

每个中心—邻居元素查询 $(i,a)$ 的标签为：

$$
\mathbf f_{i,a}=\left[C_{i,a},\mathbf P_{i,a},\mathbf Q_{i,a},
\dot C_{i,a},\dot{\mathbf P}_{i,a},\dot{\mathbf Q}_{i,a}\right]\in\mathbb R^{18}.
$$

| 分组 | 分量数 | irrep | 单位 |
|---|---:|---|---|
| $C$ | 1 | $0e$ | 无量纲 |
| $P$ | 3 | $1o$ | 无量纲 |
| $Q$ | 5 | $2e$ | 无量纲 |
| $\dot C$ | 1 | $0e$ | fs⁻¹ |
| $\dot P$ | 3 | $1o$ | fs⁻¹ |
| $\dot Q$ | 5 | $2e$ | fs⁻¹ |

一个结构中，为每个原子查询该结构出现的全部元素，因此查询数为 $N S_G$。某元素在中心截断邻域内没有邻居时，对应目标为零，仍参与监督。

## 3. τ=0 与 τ=2 的时间监督

构造恒速伪轨迹：

$$
R(t_k)=\operatorname{wrap}_H(R_0+t_kU),\qquad U(t_k)=U,
\qquad t_k=k\delta t_{\rm pre}.
$$

- $\tau=0$：$t_0=0$，每个查询监督 18 个分量。
- $\tau=2$：$t_k\in\{0,5,10\}$ fs，每个查询监督 $3\times18=54$ 个分量。

对 $t=5,10$ fs 的位置重新建立 PBC 邻居集合，并重新计算该时刻的六组标签：

$$
\mathbf f_{i,a}(t_k)=
\left[F_{i,a}(R(t_k)),\ D_UF_{i,a}(R(t_k))\right],
\qquad F=(C,P,Q).
$$

未来图只用于标签计算；骨干始终只运行初始图 $G_0$ 一次。未来时刻的输出是初始特征上的直接时间条件预测，没有把前一个预测结果再输入下一步。恒速伪轨迹也没有加入力、加速度或真实 MD 积分。

### 3.1 哪些标签预先计算，哪些在线计算

| 内容 | 计算时机 |
|---|---|
| 初始 PBC 图、距离、方向、$w,w'$、初始 C/P/Q | MP20 缓存准备阶段 |
| 随机速度、初始 $\dot C/\dot P/\dot Q$ | 每次取样在线计算 |
| $t=5,10$ fs 的位置、PBC 图和全部六组标签 | τ=2 每次取样在线计算 |

因此，当前训练不是先为每个结构写死一组速度和全部未来标签。速度会随训练 epoch/draw 改变；验证保持固定采样。

## 4. TrajCast 骨干如何提供这些预测

### 4.1 改造位置：在 MD 读出前增加特征接口

原 MD 路径可以分解为：

$$
F_{\rm MD}=\mathcal C_{\rm mom}\circ L_{\rm readout}\circ
L_{\rm compression}\circ B_\theta.
$$

本项目新增 `EfficientTrajCastModel.forward_features()`，其路径为：

$$
(Z,R,U,H,G_0)
\xrightarrow{\text{元素、边长度、速度模长与球谐编码}}
\texttt{LinearInit}
\xrightarrow{\texttt{mp\_layer\_0,1,2}}
h_i.
$$

预训练调用它时跳过 MD 目标归一化，停在 `LinearCompression` 之前。正常 MD `forward()` 仍然继续执行原来的两个线性读出层及守恒投影。

这次改造保留原编码与消息传递结构，通过新增接口取得隐藏特征，再接入任务专用头；没有用新的 GNN 替换原骨干。

当前最后一层的特征空间由构造配置给出：

$$
h_i\in\bigoplus_{\ell=0}^{2}\left(32\times\ell o\ \oplus\ 32\times\ell e\right),
\qquad \dim h_i=32\times2\times(1+3+5)=576.
$$

预训练头从中选择：

$$
h_i^{0e}\in\mathbb R^{32\times1},\qquad
h_i^{1o}\in\mathbb R^{32\times3},\qquad
h_i^{2e}\in\mathbb R^{32\times5}.
$$

三个块合计 288 个数值分量。其他奇偶性块仍属于骨干内部特征，但不直接接到当前 C/P/Q 读出。此版本的头直接使用最终节点特征，没有单独把最终边消息接为另一条预测支路。

### 4.2 元素条件的等变读出公式

用可训练元素嵌入 $\eta_a\in\mathbb R^{32}$ 经两层 SiLU MLP 产生通道混合权重和标量偏置：

$$
(A_a,b_a)=g_\phi(\eta_a).
$$

令 $b\in\{\mathrm{static},\mathrm{derivative}\}$，$M_\ell=32$，$p_\ell=(e,o,e)$。每个输出分量为：

$$
\widehat z_{i,a,m}^{(b,\ell)}=
\frac{1}{\sqrt{M_\ell}}\sum_{c=1}^{M_\ell}
A_{a,\ell,c}^{(b)}h_{i,c,m}^{\ell p_\ell}
+\mathbf1_{\ell=0}\,b_a^{(b)}.
$$

| 输入特征 | 静态读出 | 导数读出 |
|---|---|---|
| $h^{0e}$ | $\widehat z_C$ | $\widehat z_{\dot C}$ |
| $h^{1o}$ | $\widehat z_P$ | $\widehat z_{\dot P}$ |
| $h^{2e}$ | $\widehat z_Q$ | $\widehat z_{\dot Q}$ |

同一 irrep 的所有磁分量共享通道权重；偏置只加入标量。这样，读出保持相应的 O(3) 等变性。$\widehat z$ 是 RMS 归一化空间中的预测，物理量由 $\widehat f_g=s_g\widehat z_g$ 恢复。

### 4.3 τ=2 的时间条件头

τ=2 保留一个当前时刻头 $H_0$，增加一个由两个未来时刻共享的头 $H_f$：

$$
h=B_\theta(G_0,Z,U),\qquad
\widehat z(0)=H_0(h,a),\qquad
\widehat z(t)=H_f(h,a,t),\quad t\in\{5,10\}\ \mathrm{fs}.
$$

未来头将元素嵌入与时间编码相加：

$$
\xi_a(t)=\eta_a^{(f)}+
\operatorname{MLP}_t\!\left(\frac{t}{10\ \mathrm{fs}}\right),
\qquad (A_a(t),b_a(t))=g_f(\xi_a(t)).
$$

`MLP_t` 为 $1\to32\to32$ 的两层 SiLU MLP。当前头和未来头具有各自的参数与元素嵌入；$5$、$10$ fs 共享同一个未来头，通过时间输入区分。

```mermaid
flowchart TB
  subgraph PRE[MP20 预训练]
    I[初始元素、位置、随机速度、PBC图] --> B[原编码与三层消息传递骨干]
    B --> H0[当前时刻几何头]
    B --> HF[时间条件未来头]
    H0 --> Y0[C P Q 及瞬时导数：0 fs]
    HF --> YF[C P Q 及瞬时导数：5和10 fs]
  end
  B -->|仅迁移骨干权重| BM
  subgraph MD[石英微调]
    IM[真实MD输入状态] --> BM[相同结构的骨干：继续训练]
    BM --> HM[重新初始化的MD线性读出]
    HM --> CM[线性动量投影]
    CM --> YM[位移和下一时刻速度]
  end
```

## 5. 归一化与预训练目标函数

### 5.1 每个 irrep 分组使用一个 RMS

对分组 $g\in\{C,P,Q,\dot C,\dot P,\dot Q\}$，维度为 $d_g\in\{1,3,5,1,3,5\}$。归一化只使用所选 MP20 训练子集中的固定 512 个结构估计，累加时使用 float64：

$$
s_{k,g}=\max\left\{10^{-8},\sqrt{
\frac{\displaystyle\sum_{G\in\mathcal D_{\rm norm}}
\sum_{i\in\mathcal V_G}\frac1{S_G}\sum_{a\in\mathcal S(G)}
\frac{\lVert f_{i,a,g}(t_k)\rVert_2^2}{d_g}}
{\displaystyle\sum_{G\in\mathcal D_{\rm norm}}|\mathcal V_G|}
}\right\}.
$$

$\mathcal V_G$ 为至少有一条邻边的有效中心集合。使用 draw=0 的固定速度采样估计 RMS；验证和测试不参与估计。τ=0 使用 6 个尺度，τ=2 使用 $3\times6$ 个时刻／分组尺度。按整个 irrep 使用同一个尺度，保持旋转等变结构。

### 5.2 分组误差与单时刻损失

对一个 batch，记有效中心总数为 $N_{\mathcal V}$：

$$
E_{k,g}=\frac1{N_{\mathcal V}}
\sum_G\sum_{i\in\mathcal V_G}\frac1{S_G}\sum_{a\in\mathcal S(G)}
\frac1{d_g}\left\lVert\widehat z_{i,a,g}(t_k)-
\frac{f_{i,a,g}(t_k)}{s_{k,g}}\right\rVert_2^2.
$$

每个中心先对其元素查询平均，再对中心平均；不同维度的 irrep 先按分量平均。这样，元素种类更多的结构或 5 维 Q 不会仅因查询／分量数更多而自动占更高权重。

$$
L_k=\frac{0.2}{3}(E_{k,C}+E_{k,P}+E_{k,Q})
+\frac{0.8}{3}(E_{k,\dot C}+E_{k,\dot P}+E_{k,\dot Q}).
$$

### 5.3 两种 τ 的总损失

$$
L_{\tau=0}=L_0,\qquad
L_{\tau=2}=L_0+\lambda_f\frac{L_1+L_2}{2}.
$$

当前 τ=2 从随机初始化开始，`warmup_epochs=0`、`ramp_epochs=1`，所以从第 1 轮起 $\lambda_f=1$，骨干、当前头和未来头联合训练。没有沿用旧 τ=0 的 epoch500 权重。

注意：τ=2 的总损失包含额外的未来项，其数值尺度不等同于 τ=0 总损失。比较两种预训练的收敛时，应对齐时刻和分组；下游 MD 使用同一 MD 指标，可以在相同 Y 和 epoch 下直接比较。

## 6. 与原 TrajCast MD 预测共享什么、改变什么

### 6.1 MD 输出是位移与下一时刻速度

当前石英数据与 TrajCast 推理代码的语义为：

$$
F_{\rm MD}(Z,R_n,v_n,H)
=(\widehat{\Delta r}_n,\widehat v_{n+1}),
\qquad
R_{n+1}=\operatorname{wrap}_H(R_n+\widehat{\Delta r}_n),
\qquad v_{n+1}=\widehat v_{n+1}.
$$

**`update_velocities` 对应 $v_{n+1}$，不是 $v_{n+1}-v_n$。** 若需要速度增量，可以再计算 $\widehat{\Delta v}=\widehat v_{n+1}-v_n$；现有训练标签与网络输出没有采用这一差值定义。代码中的 ballistic 对照因此为 $(30v_n,v_n)$。

MD 读出只需要两个 $1o$ 向量：

$$
h_i^{1o}\in\mathbb R^{32\times3}
\xrightarrow{W_c}\mathbb R^{8\times3}
\xrightarrow{W_r}\mathbb R^{2\times3},
\qquad 2\times3=6.
$$

两个线性层对应 `LinearCompression`、`LinearReadOut`，再经过原有守恒投影。当前设置启用零净线性动量约束，未启用角动量修正。以零净动量为例，物理空间中的投影可写为：

$$
\widehat{\Delta r}_i\leftarrow\widehat{\Delta r}_i-
\frac{\sum_jm_j\widehat{\Delta r}_j}{M},\qquad
\widehat v_i^+\leftarrow\widehat v_i^+-
\frac{\sum_jm_j\widehat v_j^+}{M}.
$$

实际实现先利用目标 RMS 在归一化／物理空间之间换算，再做上述质量加权修正。

### 6.2 微调损失

仅用当前 Y 对应的石英训练子集估计位移和新速度 RMS：

$$
s_r^2=\frac1{3N_{\rm train}}\sum_{i\in\mathcal D_{\rm train}^{Y}}
\lVert\Delta r_i\rVert_2^2,\qquad
s_v^2=\frac1{3N_{\rm train}}\sum_{i\in\mathcal D_{\rm train}^{Y}}
\lVert v_i^+\rVert_2^2.
$$

这里 $N_{\rm train}$ 为训练子集全部输入／输出对的原子总数。对一个包含 $N_B$ 个原子的 batch：

$$
L_{\rm MD}=\frac1{6N_B}\sum_{i\in B}
\left[
\left\lVert\frac{\widehat{\Delta r}_i-\Delta r_i}{s_r}\right\rVert_2^2+
\left\lVert\frac{\widehat v_i^+-v_i^+}{s_v}\right\rVert_2^2
\right].
$$

当前微调只优化 $L_{\rm MD}$，不附加 C/P/Q 或未来几何损失。

### 6.3 权重迁移与模块对照

$$
\theta_B^{\rm FT}(0)\leftarrow\theta_B^{\rm PRE}(1000),\qquad
\theta_{\rm MD}^{\rm FT}(0)\sim\text{原 MD 头的随机初始化},
$$

$$
(\theta_B^{\rm FT},\theta_{\rm MD}^{\rm FT})
\leftarrow\operatorname{Adam}\!\left(\nabla L_{\rm MD}\right).
$$

| 模块／内容 | 预训练 | MD 微调／推理 |
|---|---|---|
| 元素、距离、速度编码；`LinearInit`；三层消息传递 | 参与计算与学习 | 加载预训练骨干后继续学习 |
| 最终节点特征 | 几何头读取 $0e,1o,2e$ | MD 线性头读取 $1o$ |
| C/P/Q 及导数读出头 | 训练 | 不加载、不参与计算或更新 |
| 时间条件未来头 | τ=2 时训练，5/10 fs 共用 | 不加载、不参与计算或更新 |
| MD 两层线性头 | 冻结且跳过 forward | 重新初始化并训练 |
| MD 目标 RMS、目标归一化层 | 不用于几何预测 | 由当前 Y 的训练子集设置 |
| 守恒投影 | 几何头路径不调用 | 保留原 MD 路径 |
| 学习目标 | 伪轨迹几何与运动学统计 | 真实 MD 的位移与下一时刻速度 |
| 推理方式 | 初始隐藏特征直接预测各监督时刻 | 每次预测 30 fs，再自回归滚动 |

导出的 `backbone_state_dict` 保留 `_encoding.*`、`_int_out.*` 中可迁移的骨干张量，并排除 MD 归一化、两个 MD 读出层及 `avg_num_neighbors` 缓冲区；不复制预训练几何头。迁移前严格核对元素顺序、截断、骨干配置、全部键与张量形状。下游保留自身归一化、固定邻居归一化值及守恒设置。

MD 优化器和 scheduler 重新创建，不继承预训练 AdamW 状态。微调中的骨干持续更新，并未冻结；从头训练 baseline 使用相同 MD 架构、子集、RMS 和训练预算，所有权重随机初始化。

## 7. 实验设置与选择策略

### 7.1 当前共享骨干与参数量

| 项目 | 当前设置 |
|---|---|
| 模型类 | `EfficientTrajCastModel` |
| 后端与单位 | e3nn；长度 Å、时间 fs、质量 amu |
| 消息传递层数／隐藏通道 | 3 层／每个 irrep 32 通道 |
| 最大旋转阶 | $\ell_{\max}=2$，最后一层同时包含奇、偶两种 parity |
| 共享元素字典 | 88 种，所有 X 保持相同顺序和大小；石英使用其中 O、Si |
| 截断半径 | 5 Å |
| 边径向基 | 8 个可训练 Bessel 基；polynomial cutoff 阶数 6 |
| 速度模长编码 | 8 个 fixed Gaussian 基；`vel_max=0.1` Å/fs，这是基函数配置范围，不是随机速度硬裁剪 |
| 边／速度条件 MLP | 两个隐藏层均 32，SiLU |
| 邻居归一化常数 | `avg_num_neighbors=10.0`；不是实际每个原子的邻居数 |
| 几何头元素嵌入维度 | 32 |
| 几何条件 MLP | $32\to32\to194$；两组通道混合权重及两个标量偏置 |
| 未来时间 MLP | $1\to32\to32$，输入 $t/(10\mathrm{fs})$ |

以下为该 88 元素、32 通道、3 层模型的参数元素数，**不含 buffer**；总参数数包含仍挂在预训练模型内但被冻结的 272 个 MD 读出参数：

| 模型／部分 | 总参数数 | 预训练或微调时可训练参数数 |
|---|---:|---:|
| 可训练共享骨干 | 1,736,776 | 1,736,776 |
| MD 两层线性读出 | 272 | 预训练为 0；MD 微调为 272 |
| 当前几何头 $H_0$ | 10,274 | 10,274 |
| 时间条件未来头 $H_f$ | 11,394 | τ=2 时为 11,394 |
| τ=0 预训练完整模型 | 1,747,322 | 1,747,050 |
| τ=2 预训练完整模型 | 1,758,716 | 1,758,444 |
| MD 微调／baseline 完整模型 | 1,737,048 | 1,737,048 |

其中 MD 读出参数数为 $32\times8+8\times2=272$，等变线性层对三个向量分量共享权重。几何头与未来头只存在于预训练模型中，因此它们不增加当前 MD 推理模型的参数量。

### 7.2 预训练与下游训练配置总表

| 设置 | τ=0 预训练 | τ=2 预训练 | MD 微调 | 从头 MD baseline |
|---|---|---|---|---|
| 数据 | MP20 静态晶体 | 同左 | 石英 MD 输入／输出对 | 与对应微调同一子集 |
| 输入速度 | 300 K 随机速度，去质心速度 | 同左，伪轨迹各时刻保持同一 U | 数据给出的真实输入速度 | 同左 |
| 监督 | 六组 C/P/Q 与导数 | 三时刻的同样六组量 | 位移与新速度 | 同左 |
| 时间 | 0 fs | 0、5、10 fs | 预测间隔 30 fs | 同左 |
| 正式轮数 | 1000 | 1000 | 1000 | 1000 |
| 早停 | 无 | 无 | 关闭 | 关闭 |
| 精度 | FP32 | FP32 | FP64 | FP64 |
| 优化器 | AdamW | AdamW | Adam，AMSGrad=True | 同左 |
| 初始学习率 | $10^{-3}$ | $10^{-3}$ | 骨干 $10^{-2}$，MD头 $10^{-2}$ | 全部参数 $10^{-2}$ |
| 权重衰减 | $10^{-5}$ | $10^{-5}$ | 0 | 0 |
| 梯度范数裁剪 | 1.0 | 1.0 | 0.5 | 0.5 |
| batch | 动态图预算，见下文 | 同左，按初始图预算组批 | 56 个构型，最后不足56的batch保留 | 同左 |
| 梯度累积 | 4 个 microbatch，按有效中心数加权 | 同左 | 1，不额外累积 | 同左 |
| batch 图预算 | 边≤40,000；节点≤2,048；查询≤8,192 | 同左；未来标签图不作为额外骨干输入图 | 每图162节点 | 同左 |
| 速度采样 | 每结构每轮4次；验证1次 | 同左 | 不额外随机采样 | 同左 |
| DataLoader workers／CPU线程 | 4／1 | 4／1 | 2／1 | 同左 |
| 归一化估计 | 所选训练子集的固定512结构，6个RMS | 固定512结构，3×6个RMS | 所选 Y 训练子集，两个RMS | 与对应微调相同 |
| 损失权重 | 静态0.2、导数0.8 | 每时刻同左；当前项＋未来两项平均 | 6维归一化MSE | 同左 |
| LR scheduler | 当前实现无 scheduler | 当前实现无 scheduler | ReduceLROnPlateau，factor=0.8，patience=20 epochs，threshold=0 | 同左 |
| 最低 LR | 不适用 | 不适用 | 两个参数组均 $10^{-4}$ | $10^{-6}$ |
| 骨干冻结 | 正常训练骨干 | warmup=0，从第1轮联合训练 | 不冻结 | 不冻结 |
| 每个实验设备数 | 单 GPU | 单 GPU | 单 GPU | 单 GPU |

预训练配置模板中的 `training.epochs: 10` 是早期默认值；上述正式运行通过实际运行 YAML 或 CLI 覆盖为 1000。τ=2 的正式配置使用 `--from-scratch`；代码中保留的历史 epoch500 迁移分支不代表当前 τ=2 的初始化方式。τ=0、X=100% 的原实验曾在同一次训练基础上续训到累计1000ep；新的子集实验从随机初始化开始。

多张工作区并行运行独立实验，不是把一个实验分成 8 卡 DDP；batch56 也不是跨8卡的合计 batch。上述大 batch 是本项目实测采用的协议，不能视为严格复现原论文的 batch2 配置。

### 7.3 数据规模、公平子集和图大小

| 比例 | MP20 不同训练结构 $N_X$ | 每个预训练 epoch 的速度采样构型数 $4N_X$ | 石英训练对数 $N_Y$ |
|---|---:|---:|---:|
| 100% | 27,136 | 108,544 | 5,000 |
| 50% | 13,568 | 54,272 | 2,500 |
| 25% | 6,784 | 27,136 | 1,250 |
| 10% | 2,714 | 10,856 | 500 |

- MP20 缓存验证集固定 9,047 个结构；当前预训练不利用 MP20 测试标签选择权重。
- 石英验证集固定 1,250 对，测试集固定 1,000 对，各 Y 保持一致。
- 子集抽样 seed 为 **20261216**，与模型 seed42/43 分开；两套数据各自满足 10% ⊂ 25% ⊂ 50% ⊂ 100%。
- 石英50%沿用原先固定的索引；25%与10%在该半量集合内抽取。每个 Y 的 baseline、τ=0 和 τ=2 共用索引与 RMS。
- MP20 先固定结构集合，再采样随机速度；降低 X 不改变元素词表。每个 X 的归一化仅使用该 X 的训练结构。
- MP20 预处理对过小周期晶胞显式扩胞至至少8个原子，然后建立PBC图和采样速度；这一扩胞与用边位移表示周期镜像是不同操作。
- 当前石英每个构型有162个原子（54 Si＋108 O），PBC图仍为162节点；周期镜像由边及 `shifts` 表示。batch56包含9,072个节点。

### 7.4 每轮更新量与实验比较口径

石英每轮 optimizer update 数为：

$$
U_Y=\left\lceil\frac{N_Y}{56}\right\rceil,
\qquad U_{\rm total}=1000U_Y.
$$

| Y | 每轮更新数 | 1000轮总更新数 |
|---|---:|---:|
| 100% | 90 | 90,000 |
| 50% | 45 | 45,000 |
| 25% | 23 | 23,000 |
| 10% | 9 | 9,000 |

因此当前不同 Y 对齐的是 epoch 数，不是 optimizer update 数。若研究相同总计算／更新预算下的数据效率，需要另外增加对应对照。

模型种子方面，当前 seed42 已安排两种 τ 与四档 X/Y 的完整组合；seed43 保留已完成的全量预训练，以及 τ=0、X=100% 的全量／半量 MD 对照，并安排 τ=0 子集预训练。未提交的 seed43 微调不能在报告结果中视为已运行或已验证。

### 7.5 检查点保存、迁移和评估选择

| 阶段／实验 | 保存策略 | 实际选择策略 |
|---|---|---|
| 原 τ=0、X=100% 预训练 | epoch500、epoch1000 | 当前所有微调固定使用 epoch1000 |
| τ=0、seed42 子集预训练 | epoch250/500/750/1000 | 固定使用各自 X 的 epoch1000 |
| τ=0、seed43 子集预训练 | epoch500、epoch1000 | 当前记录保留这两轮；不擅自替换预定来源 |
| τ=2 全量与子集预训练 | epoch250/500/750/1000 | 固定使用各自 X 的 epoch1000 |
| 正式 MD 训练 | 每轮 latest、验证改善时 best；每250轮与 final | 全部跑满1000轮；后续测试／rollout使用验证集最优 `best.pt` |

预训练的固定 epoch1000 迁移策略与 MD 的验证最优模型评估策略是两个不同选择。测试集不用于选 checkpoint。MD 初始 epoch0 只记录未训练模型的验证值；τ=0 预训练日志使用从0开始的 epoch索引，而检查点 `next_epoch` 表示已完成轮数。

当前短 rollout 评估覆盖 1,000 个测试对，并从固定随机种子选择3个初态，各使用100步平衡和3,334步生产；步长30fs，生产目标约100ps。若提前触发失稳阈值，该轨迹按提前终止记录，不能记作完整100ps稳定运行。更长 rollout 的模板参数不等于当前已完成的评估时长。

## 8. 公式与实现的对应入口

| 报告内容 | 代码入口 |
|---|---|
| 随机速度、权重、C/P/Q、解析导数与5维Q基 | [geometry.py](../trajcast/pretraining/geometry.py) |
| 固定结构、速度采样、初始标签、动态组批 | [pretraining/data.py](../trajcast/pretraining/data.py) |
| 初始图缓存、过小晶胞扩胞、静态标签 | [prepare.py](../trajcast/pretraining/prepare.py) |
| 原骨干特征接口与MD读出 | [models.py](../trajcast/model/models.py) |
| 元素条件几何头与严格骨干迁移 | [pretraining/model.py](../trajcast/pretraining/model.py) |
| 三时刻标签、未来头和时间损失 | [temporal.py](../trajcast/pretraining/temporal.py) |
| 静态预训练loss、RMS、AdamW、保存 | [pretraining/train.py](../trajcast/pretraining/train.py) |
| 三时刻训练与固定结构子集 | [train_temporal.py](../trajcast/pretraining/train_temporal.py) |
| 石英数据、两个目标RMS | [finetuning/data.py](../trajcast/finetuning/data.py) |
| 微调／baseline、分组学习率、完整epoch训练 | [train_paper.py](../trajcast/finetuning/train_paper.py) |
| MD速度字段解释与滚动更新 | [trajectory.py](../trajcast/data/trajectory.py)、[forecast.py](../trajcast/model/forecast.py) |
| 当前微调配置 | [quartz_finetune_lr1e2_batch56.yaml](../configs/quartz_finetune_lr1e2_batch56.yaml) |
| 时间与基础预训练配置 | [pretrain_temporal_scratch.yaml](../configs/pretrain_temporal_scratch.yaml)、[pretrain_mp20.yaml](../configs/pretrain_mp20.yaml) |
| 子集固定方法 | [prepare_fair_subsets.py](../scripts/prepare_fair_subsets.py) |

本报告用于解释当前方法与实验设置；学习曲线是否完成、不同种子的统计显著性以及长时间稳定性，应分别依据相应实验输出判断。
