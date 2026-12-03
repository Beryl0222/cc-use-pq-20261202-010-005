# 湖岸多时相软对齐算子

用于比较同一段湖岸在不同时期采得的样带。采样位置不必等距，观测可缺少部分波段或部分样点。对齐会在允许的物理距离内综合反射、偏振、纹理等连续特征，同时给出路径占用概率与供学习器使用的梯度。包含 NumPy CPU 实现、一个合成湖岸观测生成器和离线核对入口。

## 开始使用

在 Python 3.11 和 `requirements.txt` 所列版本就绪后，从目录根运行：

```sh
python -m lakewarp sample ./example
python -m lakewarp align ./example/pair.json ./example/aligned.npz
python -m lakewarp inspect ./example/aligned.npz --cell 0 0 --replay
python -m lakewarp evaluate ./example/aligned.npz ./example/reference.json
python -m lakewarp project ./example/aligned.npz ./example/signal.json ./example/projected.json --boundary 0
python -m lakewarp area ./example/pair.json ./example/area.json ./example/area-out.json
python -m lakewarp batch ./example/batch.json ./example/batch-out --workers 2
python -m lakewarp train ./example/training.json ./example/fitted.json
python -m lakewarp train ./example/training.json ./example/fitted.json --resume ./example/fitted.json
```

`python -m lakewarp --help` 列出其他入口。各子命令都有帮助。 `audit` 用于区分几何廊道、缺少共同可用波段与路径中断，加入 `--direction` 可核查特征梯度。 `crossing` 接受区间列表，每项含 `label, start_row, stop_row, low, high`，行号为从零起算的半开区间，距离为闭区间。报告为路径至少一次穿过范围的概率。 `sensitivity` 对固定网格和缺测掩码的连续参数做方向差分。

## 数据与数值口径

一份样带含 `station`、唯一波段名称数组 `channels`、按米递增的 `metres`，以及行对样点、列对波段的 `features`。缺测写 `null`，也可提供同形布尔数组 `valid`。连续量为有限数。适用波段的中心、尺度和非负权重可通过 `lakewarp.calibration.fit` 由另一批样带估计。比较同一对观测使用同一份标定。零权波段和未达到最小共同权重的格点均不提供特征证据。

允许匹配的右侧范围由前一期位置、输入平移量与半径决定。每个允许格的发射代价包含共同有效波段上按权重归一的伪 Huber 残差，以及缺测与位置代价。路径从左上角到右下角，前进允许同行、同列或对角，前两种步子各有代价。没有完整可行路径时返回 `unreachable` 和原因，无概率或梯度，命令行返回 2。正常结果给出整个路径族的自由能，定义为 `-temperature * log(sum(exp(-path_cost / temperature)))`，可小于零。开启 `viterbi` 可另外取得最小代价路径。同一个样点可参与多个配对，因此路径占用概率的行和可以大于一。投影及人工定位评价按各行总量归一，投影还会单独检查目标值的有效质量，支持不足的行列为空。

`gradient` 返回自由能对两侧原特征坐标的梯度。掩码和允许候选集合在求导时固定。标定尺度参与链式求导，失效波段的梯度为零。 `Transport.adjoint` 的作用域为固定路径概率时由投影输出回传给后期信号，它不回传路径概率随特征变化的导数。模板拟合对可达样本的自由能按样本权重与长度合并，在固定坐标和原缺测掩码下优化特征值。

## 结冰面积回传与面积损失梯度

把后期结冰概率沿对齐路径族映射回前期坐标后，每个前期样点的断面面积为 `A_i = a_i · y_i`：`a_i` 是该样点的代表面积（如沿带 Voronoi 长度乘断面有效宽度），`y_i` 是后期有效概率按可用投影质量 `F_i = Σ_j p_ij·m_j` 归一的加权平均，`m_j` 为后期概率自身的有效掩码。支持门槛 `F_i ≥ τ·M_i`（`M_i = Σ_j p_ij`，默认 `τ=0.65`，与 `project` 同口径）不满足的行标记为 `computable=False`，面积保持为不可计算而非零面积，调用方传入的该行外部梯度会被强制清零并在 `ignored_upstream_rows` 登记。

`lakewarp.area.area_gradient(left, right, calibration, settings, representative_area, probability, probability_valid, upstream, minimum_fraction=..., edge_tolerance=..., edge_policy=...)` 是可复用调用，其中 `upstream[i] = ∂L/∂A_i` 是调用方自定义面积损失（如合成样段的局部人工面积平方损失，可用 `AreaSegment` 与 `segment_area_loss(area, segments)` 构造）的外部梯度。它返回 `AreaResult`，包含逐行 `mapped_probability`、`area`、`computable`、`effective_mass`、`total_mass`、`quality`、边缘标记、`total_area` 与工作数组预算记录，以及三组梯度：

* `left_gradient` / `right_gradient`：损失对两期**原始特征**矩阵的梯度，坐标与 `align(..., gradient=True)` 的自由能梯度完全一致（含标定尺度链与失效位零），可直接相加后交给学习器；
* `probability_gradient`：损失对后期**有效概率** `q_j` 的梯度，包含同一后期列被多行廊道共用的累加。

关键在于梯度不只走 `y = N/F` 对 `q` 的线性部分：`v_i,k = ∂L/∂p_ik = d_i·m_k·(q_k−y_i)/F_i`（`d_i = a_i·u_i`）显式包含分母对路径概率的依赖；随后用前向/后向奖励期望递推计算路径协方差 Hessian-向量积，把信号沿**每条候选路径**回传到格点代价，再经 `LocalCosts` 的特征导数回到两期原特征，跨行使路径耦合完整保留。实现只做消息扫描与按行缓冲，不展开路径列表，也不建立稠密候选矩阵；额外的 packed 数组与累加器字节按 `area_extra_bytes` 从 `Settings.memory` 预留后交给 `workspace.choose`，`full`/`checkpoint`（含预算恰好压到检查点峰值）策略给出逐位一致的梯度。`check_area_gradient(...)` 提供与 `check_adjoint` 同风格的中心差分核对（可传 `AreaDirection` 联合扰动两期特征与概率）。

支持门槛的切换边缘（`|F_i−τM_i| ≤ edge_tolerance·max(1,F_i,τM_i)`）会在 `edge`/`edge_rows` 中逐行明示，结果 `status="support-edge"` 且 `differentiable=False`；返回的梯度只是当前有效掩码分支的固定掩码单侧导数，绝不混合两侧。`edge_policy="raise"` 时抛出 `SupportEdge`，其 `result` 属性仍携带已算好的证据与该分支梯度，调用方可据此降步长或重估。CLI 入口 `python -m lakewarp area pair.json area.json area-out.json` 的输入 JSON 含 `representative_area`、`probability`、`upstream`，可选 `probability_valid`、`minimum_fraction`、`edge_tolerance`、`edge_policy`；`sample` 生成的 `area.json` 是完整示例。

## 内存及制品

默认优先用完整前向表，预算不足时保存若干压缩行并按块从后向前重算。只求能量可用滚动行。预算估算覆盖主要 NumPy 工作数组、检查点与结果，输入已持有内存、Python 运行时和制品写入不计入预算。批处理还为前序波次返回的结果预留空间。所有批制品写好后才更新 `batch-result.json`，旧结果文件可继续通过原清单核查。

对齐制品固定原观测、标定、参数、压缩坐标和输出数组，清单指纹用于完整性检查。 `inspect --replay` 重新运行核对内容。由于不同机器的浮点向量计算可能有细小差异，数值数组按固定容差复核，整数坐标与路径精确比较。内容指纹验证不替代可信来源认证。续拟合记录同一训练合同及各轮步长、损失与模板指纹，输入或规程不同须另开拟合。

```sh
python -m unittest discover -s tests -v
python -m compileall -q lakewarp
python -m lakewarp.acceptance
```
