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
