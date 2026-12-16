# GPT optimizer study · GPT 优化器对比

How does the learning rate affect generalization at a fixed token budget? Six character-level GPT runs use the same Shakespeare corpus, 24 layers, 16 attention heads and 92.16 million prediction tokens each. The lowest final validation loss came from SGDM at 0.05. SGDM at 0.1 reached the lowest intermediate loss, which illustrates why checkpoint selection matters.

在相同训练预算下，学习率如何影响泛化？六组实验均使用莎士比亚字符语料、24 层 GPT 和 16 个注意力头，每组训练 5,000 步。SGDM 在学习率 0.05 时终点验证损失最低，学习率 0.1 时则取得全程最低的单次验证损失。选择哪个检查点会影响比较结果。

|Optimizer 优化器|Peak LR 峰值学习率|Final loss 终点验证损失|Best loss 最低验证损失|
|---|---:|---:|---:|
|AdamW|0.0003|4.0269|1.5606|
|AdamW|0.00015|3.8040|1.5489|
|Muon|0.01|4.0545|1.5416|
|Muon|0.005|4.1389|1.5521|
|SGDM|0.1|1.6527|1.5085|
|SGDM|0.05|1.5554|1.5435|

![Validation loss by token count · 验证损失曲线](results/comparison_tokens_vs_tokens.png)

## Reproduce · 复现

Use Python 3.12 and PyTorch 2.9+ for native Muon. The checks and plots run on CPU. Full runs need a CUDA GPU with about 20 GiB available. The architecture and training loop build on nanoGPT.

使用 Python 3.12 和支持原生 Muon 的 PyTorch 2.9 以上版本。CPU 可完成检查和绘图，完整训练约需 20 GiB 显存。模型和训练循环基于 nanoGPT。

~~~
python -m pip install -r requirements.txt
python check_solution.py
python plot.py --runs-dir=results
~~~

Run the six configurations sequentially on Linux. 在 Linux 下依次训练六组配置。

~~~bash
for config in train_shakespeare_char adamw-other sgdm-default sgdm-other muon-default muon-other
do
  python train.py "config/$config.py" || break
done
~~~

[Endpoint metrics · 终点指标](endpoint_results.csv) · [Saved curves and logs · 已保存的曲线及指标](results/)
