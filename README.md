# dmrl: Domain Randomization Sensitivity for Humanoid Locomotion

本项目基于开源框架 **Humanoid-Gym** 二次开发。

> **上游**：[roboterax/humanoid-gym](https://github.com/roboterax/humanoid-gym)
> （Gu, Wang, Chen, *Humanoid-Gym: RL for Humanoid Robot with Zero-Shot Sim2Real Transfer*, [arXiv:2404.05695](https://arxiv.org/abs/2404.05695)）
> 底层依赖 ETH Zürich `legged_gym` 与 NVIDIA Isaac Gym。

## 上游提供

Isaac Gym 人形并行训练环境、PPO 基础实现、sim-to-sim (MuJoCo) 验证管线、XBot 机器人模型。

## 本仓库的研究贡献（本人独立设计实现）

- 对 **11 个域随机化参数**做单参数干预**敏感度筛选**；
- 构建 **No-DR / Manual / Random / 敏感子集 / 全量 DR 五方法**可复现实验矩阵（Stage 1–4）；
- 在 **OOD stress 场景**下系统评测 reward / tracking error / fall rate / survival time；
- 量化**参数子集 DR 与全量 DR 的鲁棒性 trade-off**。

相关工作整理为第一作者论文《Nominal Parameter Sensitivity Does Not Predict Out-of-Distribution Criticality in Humanoid Locomotion》，拟投 IEEE Humanoids 2026。

## License

继承上游 BSD-3-Clause（NVIDIA / ETH Zürich / Beijing RobotEra）。
