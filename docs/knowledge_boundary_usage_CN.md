# 运行 KronosAD 知识边界增强

新增包 `knowledge_boundary` 作用于本仓库的**冻结 Kronos-mini＋特征自编码适配器**。基础重构误差和POT仍为无监督；新增正确性探针用校准集标签训练，属于监督可靠性增强。它不直接接收原始交易CSV，也不是原版OHLC预测接口。

## 方法和输入

给定基础异常分数s和POT阈值D，基础预测为a=1[s>=D]。边界训练目标为c=1[a==y]，因此它预测“基础检测是否正确”，不把异常类本身称作幻觉。边界探针读取冻结骨干各块隐藏向量和公共分数上下文；推理时不读取真值。平衡训练的正确性logit用训练正确性比例修正后得到r，增强排序分数为a*r+(1-a)*(1-r)，操作阈值仅在独立边界验证集确定。

四个固定任务：`sapienza_15S`、`sd_stock`、`sd_crypto`、`tabformer`。数据重建由`knowledge_boundary.data`完成：Sapienza原特征、SD原序列的因果点特征、TabFormer原交易的48维工程特征，均沿用历史基础适配器的特征定义。原始标签、币种／序列ID和用户ID不作为模型特征；ID用于分组，标签只用于边界训练／验证及最终评价。

[固定协议](knowledge_boundary_protocol_CN.md)详细规定时间／组划分、坐标排序、紧凑k选择、阈值、对照和统计检验。它是已有测试分区上的回顾性实验，不能作为全新前瞻检验。

## 复现完整实验

需要完整仓库数据（稀疏检出需包含`data/supervised_financial`），以及可用的Kronos-mini下载连接。Python3.12或已资格验证的CQ Python3.13环境，先安装PyTorch和独立依赖文件：

```bash
python -m pip install -r requirements-knowledge-boundary.txt
python -m pytest tests/test_knowledge_boundary.py tests/test_boundary_evidence.py -q
```

每个任务执行三种子、两种骨干、完整测试集，默认预算固定。基础训练与POT文件不包含标签；全部六个配方和测试评分封存后才打开该任务测试标签。

```bash
python -m knowledge_boundary.experiment \
  --dataset sd_stock --device cuda \
  --output /data/kronosad-kb/sd_stock
python -m knowledge_boundary.verify \
  /data/kronosad-kb/sd_stock \
  --output /data/kronosad-kb/sd_stock/verification.json
```

其余三个任务替换`--dataset`和输出目录。完整TabFormer测试为3,782,053行，需约1GB临时输入空间及额外权重／证据空间。已有输出目录会报错，避免覆盖既有结果。`--phase qualification`或缩减步数只用于冒烟检查，不算正式成绩。不要依据测试结果更换超参数后仍称同一次留出检验。

在CQ执行时使用`scripts/run_boundary_cq.sh`：`env`检查代码与完整数据，`smoke`检查实际SD股票运行和TabFormer原生48维形状，任务名执行完整训练及独立验证。归档无`.git`时，CQ spec必须将`env.KB_SOURCE_COMMIT`设为`code.commit`的同一40位SHA；运行记录提交号及实际源码哈希。输出只写`CQ_OUTPUT_DIR`，该项目不允许付费租赁或付费Colab CU。

## 汇总结果与复用检查点

四个完整任务分别通过独立验证后生成聚合报告：

```bash
python -m knowledge_boundary.report \
  --inputs /data/kronosad-kb/sapienza_15S /data/kronosad-kb/sd_stock \
           /data/kronosad-kb/sd_crypto /data/kronosad-kb/tabformer \
  --output results/knowledge_boundary_20261212 \
  --document docs/knowledge_boundary_results_CN.md
```

输出逐种子混淆矩阵／所有指标、全部对照、均值和标准差、分组bootstrap区间、交换检验与Holm校正、选定坐标和k、环境与核验报告、中文和英文解释。旧实验结果保留，所有退步也必须公开。

私有结果包`runs/seed42/kronos/`包含适配器、三个探针、输入／隐藏／分数归一化和冻结配方；任务根目录包含固定Kronos-mini权重。`knowledge_boundary.experiment.load_fitted(run_directory, weight_directory, device)`可恢复它，评分可沿用`extract_state`、`score_features`、`predict_logits`及`prior_adjusted_score`。新数据必须使用与训练相同的特征列顺序和原尺度，不能重新拟合归一化或用新数据标签选择阈值。

仓库公开聚合证据，完整逐行分数、标签、抽样位置和检查点保留在私有CQ结果中。选定少数坐标只能说明固定探针下的预测紧凑性；本轮没有真实隐藏激活干预，不能称为因果知识旋钮。

存储版本兼容：初版任务的`test_scores.npz`为普通NPZ，紧凑证据版本保存原生logits和固定转换上下文，验证数组还可能使用可逆字节重排。统一使用`knowledge_boundary.storage.load_scores(path)`读取逻辑评分，不直接用`numpy.load`把原生logits当成最终异常分数。模型logits没有新增量化；保存时会验证恢复分数与同一次推理的原分数逐元素一致，检查点重放另做跨设备容差核验。
