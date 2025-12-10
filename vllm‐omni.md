# 开源社区信息

[社区PPT介绍](https://docs.google.com/presentation/d/1Y7t2Zm3BIISPN-_X_sDpxZMNCWir2rAx/edit?slide=id.p27#slide=id.p27)

## 开源组织

### vllm

vLLM 是 **2023 年 6 月**开源的高性能大语言模型推理与服务框架，其开源相关信息围绕核心创始团队、多类协作组织及两大开源基金会展开，具体细节如下：
* 该项目由**加州大学伯克利分校的Sky Computing Lab博士生团队**发起，核心创始成员明确包含两人，且有多位核心成员参与后续管理与研发：
  1. 李卓翰：作为核心创始人之一，他主要负责 vLLM 的高层框架设计与开源社区管理，同时还以嘉宾身份分享过 vLLM 推理引擎的构建思路，是项目对外交流与核心设计的关键人物。
  2. Woosuk Kwon：这位韩国籍博士生是项目联合创始人，其相关信息可通过领英等平台查询，他和李卓翰共同奠定了 vLLM 的早期基础。
  3. 此外，后续团队中还有 Simon Mo 负责产品与开源社区生态管理、柳晓萱专注科研导向的设计改进等，进一步推动了项目迭代。
相关组织
* vLLM 并非单一组织维护，而是形成了**学术与工业界联合的维护联盟**，涵盖实验室、科技企业等多类主体：
  1. 核心发起实验室：最初由加州大学伯克利分校的Sky Computing Lab（原 RISELabs）主导开发，该实验室此前还诞生过 Spark、Ray 等知名开源软件，为 vLLM 提供了初始的技术与研发环境支撑。同时，伯克利分校的LMSYS 组织也参与了项目相关研发与推广工作。
  2. 企业协作联盟：目前有 Anyscale、AWS、CentML、Databricks、IBM 等众多科技企业共同参与维护。其中华为作为重要支持者，积极优化 vLLM 以适配昇腾硬件，助力释放硬件算力；此外 Roblox、Snowflake 等企业也从不同维度为项目贡献技术与资源。
  3. 关键资助方：曾获得知名风投机构 Andreessen Horowitz（a16z）的大额资助，为其开源开发与相关研究提供了资金支持。
开源基金会
* vLLM 的开源治理经历了孵化与托管的阶段性变化，先后关联两大权威开源基金会，保障项目的开放性与中立性：
  1. **LF AI & Data Foundation**：2024 年 7 月 vLLM 启动该基金会的孵化流程，这一步骤让项目摆脱单一主体的独家控制，其许可证和商标实现不可撤销的开放，确保了项目治理的透明化，为全球开发者参与提供了稳定的制度保障。
  2. **PyTorch Foundation**：2025 年 5 月，vLLM 正式成为该基金会的托管项目。作为基金会扩展为伞形架构后的首批入驻项目之一，它获得了中立的知识产权治理、战略支持等资源，同时也能更好地与 PyTorch 生态融合，推动大模型推理技术与训练、部署等全流程 AI 工具的协同发展。


### vllm-omni
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/d3bbb02f-cb7f-423f-9db0-49bce8cdc5f1" />

从三位Committer的信息看，这是一个有强烈华为背景的项目：

* **Roger Wang**：华人（San Francisco）；华盛顿大学理学硕士；23年毕业，目前就职于Roblox游戏开发平台公司
* **Hongsheng Liu**：刘红升；**华为**；4.79年；19级；2012 - 分布式并行计算实验室
* **Han Gao**:高寒；**华为**；5.X年；15级；香港研究所 - AI框架与数据技术实验室

主要贡献者：

<img width="298" height="134" alt="image" src="https://github.com/user-attachments/assets/1fca9d11-7f34-414e-b44c-31495fc16dfd" />

Top 6 贡献者

<img width="924" height="700" alt="image" src="https://github.com/user-attachments/assets/af21d238-3a7d-4911-ad1d-21d51af1905f" />


## 开源时间 & 受欢迎度

25年11月正式开源，当前GitHub 600 Star，仍处于开源的最早期阶段

<img width="1322" height="1014" alt="image" src="https://github.com/user-attachments/assets/02c362d7-d11b-4bfb-8ce5-e874969b5128" />


# 定位 & 效果

1. 补齐vLLM对多模态大模型支持度较差的现状，集成DiT类模型的加速组件
2. 主打EPD分阶段部署，实现性能超越transformers，5X+性能提升
3. 与vLLM类似，主打易用性

详见PPT，这里不截图了

# 路标信息

详见PPT，这里不截图了

# 实现分析

