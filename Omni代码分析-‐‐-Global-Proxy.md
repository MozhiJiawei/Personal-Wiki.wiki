# 部署视图
<img width="591" height="861" alt="Global_Proxy" src="https://github.com/user-attachments/assets/3eaa83cc-25e2-4217-8bf1-cacea6b72851" />

说明：
* 整体支持xPyD部署模式，y当前仅支持1，多个主机组成一台Decode模型实例，对外提供服务
* 910C上，一台服务器有8卡16die，可以满足一个P节点的部署
* Global_Proxy与Prefill首节点共部署

## 容器镜像与依赖

代码中有两个docker_file以及相应的构建脚本。

<img width="865" height="275" alt="image" src="https://github.com/user-attachments/assets/6d2524c7-9be8-4f08-a018-a27c38d68817" />

```
📦 容器镜像层次:
├─ 🏠 基础镜像: registry-cbu.huawei.com/omni_infer_v1/base_py311
│   ├─ openEuler 22.03-LTS (ARM64)
│   ├─ Python 3.11.4 (源码编译)
│   ├─ 华为昇腾CANN 7.7套件
│   ├─ 科学计算包(numpy, scipy, torch等)
│   └─ 系统依赖和开发工具
│
└─ 🚀 应用镜像: registry-cbu.huawei.com/omni_infer_v1/omni_infer
    ├─ 基于上述基础镜像
    ├─ vLLM推理引擎(昇腾优化版)
    ├─ OmniInfer核心代码
    ├─ Nginx全局代理(7个负载均衡模块)
    └─ PyTorch-NPU 2.5.1
```

### 基础环境镜像


**操作系统基础**:

```dockerfile
FROM registry-cbu.huawei.com/openeuler/openeuler-aarch64:22.03-lts
```

**系统包依赖**:

- **开发工具**: git, vim, wget, Development Tools
- **网络工具**: net-tools, openssl-devel
- **系统库**: bzip2-devel, libffi-devel, sqlite-devel, pcre, libuuid-devel
- **硬件相关**: pciutils, kmod, systemd, systemd-udev

**Python环境**:

- **Python 3.11.4**: 从源码编译安装，启用优化选项
- **基础Python包**: pip, setuptools, wheel

**华为昇腾CANN套件** (完整HPC高性能计算包):

- `CANN-compiler*.run` - 编译器组件
- `CANN-toolkit*.run` - 工具包
- `CANN-runtime*.run` - 运行时环境
- `CANN-opp*.run` - 算子包
- `CANN-hccl*.run` - 集合通信库
- `CANN-aoe*.run` - 自动算子优化
- `CANN-ncs*.run` - 网络控制服务
- `CANN-fwkplugin*.run` - 框架插件
- `Ascend-aicpu*.run` - AI CPU运行时
- `Ascend910_93-opp_kernel*.run` - 910芯片算子内核
- `Ascend-cann-nnal_8.1.RC1` - 神经网络加速库

**Python科学计算依赖**:

```python
# 核心科学计算包
numpy<2.0.0, scipy, sympy, numba
# 深度学习基础
attrs, decorator, cffi, pyyaml, protobuf
# 分布式和服务
ray, tornado, requests, absl-py
# 工具包
psutil, pathlib2, setuptools_scm, typing_extensions
```

### Omni_Infer服务镜像


**基础环境**:

```dockerfile
ARG BASE_IMAGE
FROM ${BASE_IMAGE}  # 继承上面的基础镜像
```

**深度学习框架**:

- **PyTorch 2.5.1**: 主要深度学习框架
- **torch-npu**: 华为NPU适配的PyTorch版本
- **ml-dtypes**: 机器学习数据类型支持

**推理引擎核心**:

- **vLLM**: 高性能大语言模型推理引擎 (卸载原版，安装定制版)
- **vllm_ascend**: 华为昇腾适配的vLLM版本
- **compressed-tensors==0.9.4**: 模型压缩和量化支持

**OmniInfer核心组件**:

- **omni_infer源码**: 项目主要代码，以开发模式安装
- **推理引擎**: `bash bash_install_code.sh` 安装推理引擎

### 容器运行时资源配置

```txt
容器实例规格:
  Prefill容器:
    命名: omni_infer_prefill_p{node_rank}
    资源限制:
      NPU: 0-16 NPU卡专用
      内存: 500GB共享内存
      CPU: 16-32核心
    网络: host模式(高性能)
    存储挂载:
      - 模型目录: /data/models (只读)
      - 日志目录: /var/log/omni_infer
      - 配置目录: /etc/omni_infer

  Decode容器:
    命名: omni_infer_decode_d{node_rank}
    资源限制:
      NPU: 0-16卡专用
      内存: 500GB共享内存
      CPU: 8-16核心
    网络: host模式(高性能)
    存储挂载: (同Prefill)

  Proxy容器:
    命名: omni_infer_proxy_c{node_rank}
    资源限制:
      CPU: 4-8核心
      内存: 8-16GB
    网络: host模式
    端口映射: proxy_port + node_rank
```

### 挂载目录配置

容器启动脚本：

```shell
docker run -it --shm-size=500g \
  # 环境变量设置
  -e OMNI_INFER_SCRIPTS=$OMNI_INFER_SCRIPTS \
  -e RANKTABLE_SAVE_PATH={{ ranktable_save_path }} \
  -e MODEL_PATH=$MODEL_PATH \
  -e LOG_PATH=$LOG_PATH \
  # 网络和权限设置
  --net=host \
  --privileged=true \
  -u root \
  -w /data \
  # NPU设备挂载
  --device=/dev/davinci_manager \
  --device=/dev/hisi_hdc \
  --device=/dev/devmm_svm \
  --entrypoint=bash \
  # 挂载目录配置
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /etc/hccn.conf:/etc/hccn.conf \
  -v /usr/bin/hccn_tool:/usr/bin/hccn_tool \
  -v /tmp:/tmp \
  -v /data:/data \
  -v $MODEL_PATH:$MODEL_PATH \
  -v $LOG_PATH:$LOG_PATH \
  -v $SCRIPTS_PATH:$SCRIPTS_PATH \
  -v $CODE_PATH:$CODE_PATH \
  -v {{ ranktable_save_path }}:{{ ranktable_save_path }} \
  -v /usr/share/zoneinfo/Asia/Shanghai:/etc/localtime \
```

挂载目录详细信息：

* Ascend NPU 相关目录

| 宿主机路径 | 容器内路径 | 用途 |
|------------|------------|------|
| `/usr/local/Ascend/driver` | `/usr/local/Ascend/driver` | NPU驱动文件 |
| `/usr/local/dcmi` | `/usr/local/dcmi` | DCMI接口 |
| `/usr/local/bin/npu-smi` | `/usr/local/bin/npu-smi` | NPU管理工具 |
| `/etc/ascend_install.info` | `/etc/ascend_install.info` | Ascend安装信息 |
| `/usr/local/sbin` | `/usr/local/sbin` | 系统管理工具 |
| `/etc/hccn.conf` | `/etc/hccn.conf` | HCCL网络配置 |
| `/usr/bin/hccn_tool` | `/usr/bin/hccn_tool` | HCCL工具 |

* 数据和模型目录

| 宿主机路径 | 容器内路径 | 用途 |
|------------|------------|------|
| `/data` | `/data` | 数据根目录 |
| `$MODEL_PATH` | `$MODEL_PATH` | 模型文件目录 |
| `$LOG_PATH` | `$LOG_PATH` | 日志文件目录 |
| `$SCRIPTS_PATH` | `$SCRIPTS_PATH` | 脚本文件目录 |
| `$CODE_PATH` | `$CODE_PATH` | 代码库目录 |
| `{{ ranktable_save_path }}` | `{{ ranktable_save_path }}` | RankTable文件目录 |

* 系统配置目录

| 宿主机路径 | 容器内路径 | 用途 |
|------------|------------|------|
| `/tmp` | `/tmp` | 临时文件目录 |
| `/usr/share/zoneinfo/Asia/Shanghai` | `/etc/localtime` | 时区配置文件 |

### 端口分配策略

```txt
端口规划 (基于配置参数):
  全局代理:
    端口: proxy_port + node_rank
    例如: 8080, 8081, 8082...

  Prefill服务:
    Master端口: global_port_base + port_offset.P + node_rank
    API端口: base_api_port + port_offset.P + node_rank
    例如: 8503, 9001 (P0), 8504, 9002 (P1)

  Decode服务:
    Master端口: global_port_base + port_offset.D
    API端口: base_api_port + port_offset.D + node_rank
    例如: 8603, 9101 (D0), 8603, 9102 (D1)

  内部通信:
    HCCL通信: 动态分配
    KV缓存: 5568 (ZMQ)
    健康检查: HTTP探针
```

# 开发视图

## 目录结构概览

```
tools/
├── README.md                    # PD运行文档，包含详细的部署示例
├── scripts/                     # 核心脚本工具
│   ├── pd_run.sh               # PD分离服务启动脚本
│   ├── pd_ranktable_tools.py   # Ranktable生成和管理工具
│   ├── start_api_servers.py    # API服务器启动脚本
│   ├── global_proxy.sh         # 全局代理启动脚本
│   ├── test_start_api_servers_qwen.sh  # Qwen模型测试脚本
│   ├── result.json             # 测试结果文件
│   └── apiserverlog/           # API服务器日志目录
│       └── server_0.log        # 服务器日志文件
├── docker/                      # Docker容器化工具
│   ├── build_base_py311.sh     # Python 3.11基础镜像构建脚本
│   ├── build_vllm.sh           # vLLM镜像构建脚本
│   ├── Dockerfile.openEuler.py311.CANNdev.910c  # 华为昇腾环境Dockerfile
│   └── Dockerfile.vllm-omni.source  # vLLM-omni源码Dockerfile
└── ansible/                     # Ansible自动化部署工具
    ├── README.md               # Ansible部署文档
    ├── omni_infer_inventory_used_for_CI.yml      # CI环境清单配置
    ├── omni_infer_inventory_user_for_long_term_test.yml  # 长期测试环境清单
    ├── omni_infer_server_used_for_CI.yml        # CI环境服务器配置
    ├── omni_infer_server_used_for_long_term_test.yml    # 长期测试服务器配置
    └── template/               # 配置模板目录
        ├── README.md           # 模板使用说明
        ├── omni_infer_inventory_used_for_2P1D.yml  # 2P1D部署模板
        ├── omni_infer_inventory_used_for_4P1D.yml  # 4P1D部署模板
        └── omni_infer_server_template.yml         # 服务器配置模板
```

## Ansible

## 启动脚本

## Global_Proxy负载均衡器