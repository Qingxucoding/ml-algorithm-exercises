# 游戏视觉强化学习实现对比

对照两种基于视觉输入的 DDPG 游戏控制实现，沿着截图、动作换算、经验回放、训练更新和模型保存定位差异。

## 核验内容

| 维度 | Android 实现 | Windows 实现 |
| --- | --- | --- |
| 输入和动作 | ADB 截图，RGB 特征与触屏按压 | Win32 截图，灰度特征与鼠标按压 |
| 入口 | 训练和推理分别组织 | 演示主入口调用 Actor；训练逻辑位于算法模块 |
| 回放检查 | 有限容量缓冲区 | 抽样窗口与内存保留范围分开处理 |

本项目的工作包括固定提交版本、阅读实现、设计隔离检查，以及核对论文中的比例变化和简化弹道计算。现有游戏结果来自实现作者的展示；本项目的证据范围是静态与隔离核验。

## 查看方式与来源

[论文数值核验脚本](check_paper_arithmetic.py) 只用 Python 标准库。读者可通过 `python check_paper_arithmetic.py --output review.json` 导出计算结果，还可用 `--paper-pdf` 指向自行取得的 PDF 以记录哈希。

- Android 上游 [hijkzzz/reinforcement-learning-wechat-jump](https://github.com/hijkzzz/reinforcement-learning-wechat-jump/tree/50184ab0cc62dc177000b413fe61580363d9c3e4)。
- Windows 对照 [djz233/jump_game-rl](https://github.com/djz233/jump_game-rl/tree/b071dd26946a23553db5128ade49752c37cf5318) 与 [llq20133100095/deep-tiaotiao](https://github.com/llq20133100095/deep-tiaotiao/tree/b071dd26946a23553db5128ade49752c37cf5318) 的固定提交相同。
- 论文为 Juwu Li 的 [Exploring Decision-Making Capabilities of LLM Agents: An Experimental Study on Jump-Jump Game](https://arxiv.org/abs/2509.00483v1)。
