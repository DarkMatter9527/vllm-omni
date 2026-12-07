#!/usr/bin/env bash
#
# =============================================================================
# 脚本作用：在 CI 里构建 NPU 测试镜像，并直接推送到远程镜像仓库
# =============================================================================
# 一句话概括：CI 的构建机器上没有 Docker 守护进程，所以借用 BuildKit 的客户端 buildctl，
#             把本仓库的代码和依赖打成镜像，再推送到华为云 SWR（镜像仓库）。
#
# 名词解释：
#   - BuildKit   ：Docker 官方新一代的镜像构建引擎，比传统 docker build 更快，支持并行和缓存。
#   - buildctl   ：BuildKit 的「客户端」命令行工具，本脚本执行它，向服务端发构建请求。
#   - buildkitd  ：BuildKit 的「服务端」进程，真正干构建活的地方，部署在 K8s 的独立服务里。
#   - 镜像仓库   ：集中存放镜像的地方（类似代码的 GitHub），这里是华为云 SWR。
#   - tag（标签） ：镜像的版本号，一个仓库里可以有很多 tag，用「仓库名:tag」唯一确定一个镜像。
#   - 构建上下文（context）：构建时能读到的那部分文件，本脚本为整个仓库根目录。
#   - 构建参数（build-arg）：构建时传给 Dockerfile 的变量，Dockerfile 里用 ARG 接收。
#
# 调用方式（实际调用见 .buildkite/npu/bootstrap-upload-steps.yml）：
#   bash .buildkite/npu/scripts/build-npu-image.sh Dockerfile.npu.ci <commit号> -a3
#   参数 $1 = Dockerfile 文件名（相对仓库的 docker/ 目录）
#   参数 $2 = 镜像 tag
#   参数 $3 = 设备后缀（可选），如 -a3 / -a5 / -310p，用来区分不同硬件平台产出的镜像
#
# 注意：因为构建上下文取的是 "."，本脚本必须在「仓库根目录」下执行。
# =============================================================================


# =============================================================================
# 模块 1：Shell 基础设置
# =============================================================================
# -e：任何一条命令失败（返回非 0）就立刻退出，避免带着错误继续往下跑。
# -x：把每条真正执行的命令打印到日志里，方便在 CI 日志里排查问题。
set -ex


# =============================================================================
# 模块 2：读入命令行参数
# =============================================================================
# ${1:?错误信息} 的意思是：如果第 1 个参数没传（为空），就打印错误信息并退出。
# 这是 Shell 里最简洁的「必填参数校验」写法。
dockerfile=${1:?Dockerfile is required}
image_tag=${2:?Image tag is required}
# ${3:-} 的意思是：第 3 个参数是可选的，没传就取默认值（空字符串），不会报错。
device_suffix=${3:-}


# =============================================================================
# 模块 3：读入环境变量（全部带默认值，方便 CI 和本地复用同一份脚本）
# =============================================================================
# 语法 ${变量:-默认值}：环境变量有值就用它，没值就用冒号后面的默认值。
#   image_name    ：镜像仓库里的「仓库名」。
#   image_registry：镜像仓库地址（华为云西南二区的 SWR 组织 modelfoundry）。
#   buildkitd_addr：远程 BuildKit 服务端地址，对应 K8s 里的 buildkitd-service，
#                   1234 是它默认的 gRPC 端口（客户端与服务端通信用的协议端口）。
image_name=${IMAGE_NAME:-vllm-omni-ci-npu}
image_registry=${IMAGE_REGISTRY:-swr.cn-southwest-2.myhuaweicloud.com/modelfoundry}
buildkitd_addr=${BUILDKITD_ADDR:-tcp://buildkitd-service.buildkitd:1234}
cache_ref="${image_registry}/${image_name}:build-cache${device_suffix:--a2}"


# =============================================================================
# 模块 4：打印本次要构建的目标（只影响日志可读性，不影响构建结果）
# =============================================================================
# 行首的 "---" 是 Buildkite 的日志折叠标记，会把这组输出收拢成一段可展开的日志。
echo "--- Building and pushing NPU Test Image"
echo "Image: ${image_registry}/${image_name}:${image_tag}"
echo "Dockerfile: ${dockerfile}"
echo "Registry cache: ${cache_ref}"


# =============================================================================
# 模块 5：准备构建工具 buildctl（只在缺失时才安装）
# =============================================================================
# command -v buildctl 用于判断该命令是否存在：存在返回 0，不存在返回非 0。
# &> /dev/null 把这条判断命令的输出全部丢弃，我们只关心它的退出码。
if ! command -v buildctl &> /dev/null; then
  mkdir -p /tmp/buildkit
  # 固定版本号，避免将来 BuildKit 发布不兼容的新版本，导致 CI 某天突然失败。
  buildkit_version=v0.29.0
  # 昇腾/NPU 构建机是 ARM 架构（鲲鹏 CPU），所以要下 linux-arm64 的包，而不是常见的 amd64。
  # wget -q 表示静默下载（不打印进度条）；-O 指定保存到哪个文件。
  curl -fsSL \
    "https://github.com/moby/buildkit/releases/download/${buildkit_version}/buildkit-${buildkit_version}.linux-arm64.tar.gz" \
    -o /tmp/buildkit.tar.gz
  # 解压：-x 解包，-z 表示是 gzip 压缩，-f 指定压缩文件，-C 指定解压到哪个目录。
  tar -xzf /tmp/buildkit.tar.gz -C /tmp/buildkit
  # 把可执行文件放进系统的 PATH 目录，之后就能直接写 buildctl，而不用写全路径。
  cp /tmp/buildkit/bin/buildctl /usr/local/bin/
fi


# =============================================================================
# 模块 6：拼装可选的构建参数
# =============================================================================
# build_args 是一个 Bash 数组，这里先声明为空。
# 用数组而不是拼字符串，是为了避免参数里含空格时被 Shell 错误地拆成多个参数（很常见的坑）。
build_args=()
# [[ -n "字符串" ]] 判断字符串是否非空（-n 即 not null）。
if [[ -n "${device_suffix}" ]]; then
  # 把设备后缀作为「构建参数」传给 Dockerfile 里的 ARG VLLM_ASCEND_DEVICE_SUFFIX。
  # Dockerfile 根据它决定安装哪一套昇腾（Ascend）驱动/算子包，
  # 从而让同一份 Dockerfile 产出 A2、A3、A5、310P 等不同硬件平台的镜像。
  # --opt "build-arg:名字=值" 是 buildctl 向 Dockerfile 前端传构建参数的固定写法。
  build_args+=(--opt "build-arg:VLLM_ASCEND_DEVICE_SUFFIX=${device_suffix}")
fi


# =============================================================================
# 模块 7：调用 buildctl，真正构建镜像并推送到镜像仓库
# =============================================================================
# DOCKER_CONFIG 指向存放 docker 登录凭据和证书的目录，buildctl 会从这里读取配置。
export DOCKER_CONFIG=/home/user/.docker

# 因为 Shell 的续行符 \ 后面不能夹注释，所以下面各参数的含义统一写在这里：
#
# 【一、怎么连到远程构建服务】
#   --addr      ：BuildKit 服务端地址，格式 tcp://主机:端口。
#   --tlscacert ：CA 证书（ca.pem），客户端用它验证「对面确实是真正的服务端」，防止中间人攻击。
#   --tlscert   ：客户端证书（cert.pem），向服务端证明「我是被授权的客户端」。
#   --tlskey    ：客户端私钥（key.pem），与 cert.pem 配对使用。
#   三者合起来就是常说的「双向 TLS（mTLS）」：连接双方都要出示证书，谁也不能裸连。
#
# 【二、构建什么】
#   build                      ：告诉 buildctl 本次要做的是「构建」（它还支持 prune 清理等子命令）。
#   --frontend dockerfile.v0   ：使用 BuildKit 内置的标准 Dockerfile 解析器（前端）读取 Dockerfile。
#   --local context=.          ：构建上下文 = 当前目录（仓库根）。
#                                Dockerfile 里的 COPY/ADD 只能读到这个目录下的文件。
#   --local dockerfile=./docker：Dockerfile 所在目录是仓库的 docker/ 子目录。
#   --opt filename=xxx         ：在上述目录里，具体使用哪一个 Dockerfile 文件。
#   "${build_args[@]}"         ：展开模块 6 拼好的可选参数（设备后缀）；数组为空时相当于什么都不传。
#
# 【三、凭据怎么安全地传入（避免密码进镜像）】
#   --secret id=dockerconfig,src=/home/user/.docker/config.json
#     ：把 docker 的登录凭据文件临时「挂」进构建过程，并起个名字叫 dockerconfig。
#       Dockerfile 里用 RUN --mount=type=secret,id=dockerconfig 读取它来拉私有基础镜像。
#       该文件不会被打进任何镜像层，构建结束即消失，所以账号密码不会泄漏到镜像里。
#
# 【四、产物怎么处理】
#   --output "type=image,name=...,push=true"
#     ：type=image 表示产物是镜像；name= 给出镜像的完整名字「仓库地址/仓库名:标签」；
#       push=true 表示构建完成后直接推送到远端镜像仓库，本地不保留镜像。
#
# 【五、日志形式】
#   --progress=plain ：用纯文本逐行打印构建日志，而不是动态刷新的界面，
#                      在 CI 日志里更易阅读、检索和留档。
buildctl \
  --addr="${buildkitd_addr}" \
  --tlscacert=/home/user/.docker/ca.pem \
  --tlscert=/home/user/.docker/cert.pem \
  --tlskey=/home/user/.docker/key.pem \
  build \
  --frontend dockerfile.v0 \
  --local context=. \
  --local dockerfile=./docker \
  --opt "filename=${dockerfile}" \
  "${build_args[@]}" \
  --secret id=dockerconfig,src=/home/user/.docker/config.json \
  --import-cache "type=registry,ref=${cache_ref}" \
  --export-cache "type=registry,ref=${cache_ref},mode=max,ignore-error=true" \
  --output "type=image,name=${image_registry}/${image_name}:${image_tag},push=true" \
  --progress=plain


# =============================================================================
# 模块 8：收尾，输出最终镜像地址（供后续流水线直接引用）
# =============================================================================
echo "--- Image pushed successfully"
echo "${image_registry}/${image_name}:${image_tag}"
