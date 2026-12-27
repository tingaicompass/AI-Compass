# Docker hub镜像加速

- [1.国内DockerHub镜像加速器还有哪些可用？(2024年7月18日) - 文武科技柜](https://www.wangdu.site/course/2109.html#google_vignette)
- [1.国内的 Docker Hub 镜像加速器，由国内教育机构与各大云服务商提供的镜像加速服务 | Dockerized 实践 https://github.com/y0ngb1n/dockerized](https://gist.github.com/y0ngb1n/7e8f16af3242c7815e7ca2f0833d3ea6)
- [1.推荐kubesre/docker-registry-mirrors: 多平台容器镜像代理服务,支持 Docker Hub, GitHub, Google, k8s, Quay, Microsoft 等镜像仓库.](https://github.com/kubesre/docker-registry-mirrors)
- [1.cmliu/CF-Workers-docker.io: 这个项目是一个基于 Cloudflare Workers 的 Docker 镜像代理工具。它能够中转对 Docker 官方镜像仓库的请求，解决一些访问限制和加速访问的问题。](https://github.com/cmliu/CF-Workers-docker.io)
- [1.NoCLin/LightMirrors: LightMirrors is a lightweight mirror server with caching capabilities that currently supports DockerHub, K8S, PyPI, PyTorch, and NPM.](https://github.com/NoCLin/LightMirrors)
- [2.ciiiii/cloudflare-docker-proxy: A docker registry proxy run on cloudflare worker.](https://github.com/ciiiii/cloudflare-docker-proxy)
- [2.brighill/registry-mirror: 自建简易Docker镜像加速&缓存服务，开箱即用，支持本地部署&离线使用（dockerhub、gcr.io、quay.io、nvcr.io、ghcr.io、registry.k8s.io）](https://github.com/brighill/registry-mirror)
- [2.bboysoulcn/registry-mirror: 方便地设置和启动各种镜像仓库代理](https://github.com/bboysoulcn/registry-mirror)
- [DaoCloud Public Image Mirror – 面向多源容器仓库的开源公共镜像加速与白名单同步服务](#curated-2026-daocloud-public-image-mirror)
- [HubProxy – Go 单二进制轻量级 Docker、GitHub 与 Hugging Face 统一加速代理](#curated-2026-hubproxy)
- [Docker-Proxy – 零磁盘缓存且自带可视化面板的一键自建多仓库 Docker 代理](#curated-2026-dqzboy-docker-proxy)
- [Harbor – CNCF 毕业的企业级开源云原生容器镜像与 OCI 制品仓库](#curated-2026-harbor)
- [Dragonfly – CNCF 毕业的云原生 P2P 容器镜像与 AI 模型文件分发加速系统](#curated-2026-dragonfly-p2p)
- [Spegel – 面向 Kubernetes 集群的无状态本地 P2P OCI 镜像缓存代理](#curated-2026-spegel)
- [Skopeo – 免守护进程、无需 Root 权限的跨仓库 OCI 容器镜像搬运与同步工具](#curated-2026-skopeo)
- [Unregistry – 基于 SSH 增量传层、免外部仓库直推 Docker 镜像到远程主机](#curated-2026-unregistry)

------------------------------------------------------------

<a id="curated-2026-daocloud-public-image-mirror"></a>
## DaoCloud Public Image Mirror – 面向多源容器仓库的开源公共镜像加速与白名单同步服务

#### 简介

DaoCloud Public Image Mirror 是社区广泛使用的开源公共容器镜像加速服务项目，旨在缓解国内访问海外容器仓库延迟高、拉取慢的问题。项目以纯 Mirror 方式覆盖 Docker Hub、GCR、GHCR、Quay、registry.k8s.io、MCR、NVCR 及 Ollama 等主流源站，支持零改代码的前缀加速或前缀替换，并提供服务状态与同步队列监控。

#### 核心功能

- **多源站统一前缀加速**：推荐通过直接添加 `m.daocloud.io/` 前缀拉取镜像，覆盖 Docker Hub、GCR、GHCR、Quay、k8s、MCR 与 NVCR 等主流仓库。
- **懒加载与哈希强一致**：所有缓存镜像的 SHA256 校验值均与上游源站严格一致，采用按需懒加载与 30 天缓存保留机制保障同步效率。
- **全容器运行时适配指南**：内置 Docker `daemon.json`、Podman `registries.conf`、containerd、kubeadm、kind 及 Kubernetes Webhook（repimage）最佳实践。
- **支持 AI 镜像与内网缓存**：提供 Ollama 容器与模型加速源实验支持，并配套本地内网缓存部署文档以降低团队对外网带宽的重复消耗。

#### 技术原理

项目底层基于开源镜像同步后端 `OpenCIDN/ocimirror` 运行，采用白名单与按需懒加载架构：客户端发起拉取后自动从上游仓库异步同步并缓存至国内节点，其中 Manifest 内存缓存 1 小时、Blob 缓存保留 30 天，确保镜像 Digest 与上游源站完全一致，避免篡改风险。

#### 应用场景

- **开发机与 CI/CD 快速拉取镜像**：为本地 Docker 或 Podman 配置加速源或加前缀命令，显著缩短海外基础镜像下载等待时间。
- **Kubernetes 集群初始化加速**：在 `kubeadm`、`kind` 或集群 Webhook 中替换 `registry.k8s.io` 等仓库前缀，保障节点组件稳定拉取。
- **企业内网二次缓存搭建**：参考官方 local-cache 方案在局域网部署本地镜像缓存，减少高峰期公网限流对团队构建的影响。

#### 开源与使用说明

采用 Apache-2.0 开源协议。无需自建服务器即可按官方文档使用 `m.daocloud.io/<源站>/<镜像>` 前缀拉取（例如 `m.daocloud.io/docker.io/library/nginx`）；建议优先固定 `@sha256:` 或明确版本标签，并在闲时执行大批量镜像同步。

* 项目官网：https://m.daocloud.io/
* GitHub 仓库：https://github.com/DaoCloud/public-image-mirror

------------------------------------------------------------

<a id="curated-2026-hubproxy"></a>
## HubProxy – Go 单二进制轻量级 Docker、GitHub 与 Hugging Face 统一加速代理

#### 简介

HubProxy 是一款采用 Go 编写的轻量级自托管多功能加速代理服务，单个程序即可同时提供容器镜像加速、GitHub 文件加速、Hugging Face 模型与 LFS 大文件下载加速及在线离线镜像打包功能。项目内置 Vue Web 界面，支持令牌桶限流与黑白名单访问控制，无需依赖第三方公共代理即可构建自主可控的私有加速入口。

#### 核心功能

- **多平台容器镜像代理**：兼容 Registry API v2，支持 Docker Hub、GHCR、Quay、GCR 与 `registry.k8s.io`，采用流式传输并内置 Manifest/Token 缓存。
- **GitHub 与 Hugging Face 一体加速**：统一加速 GitHub Release、Raw、Git Clone 与 API 请求，并支持 Hugging Face 模型权重及 Git LFS 大文件下载。
- **免本地 Docker 在线导出离线包**：内置 Vue SPA 页面支持搜索 Docker Hub 镜像、浏览标签，并可在线将单镜像或批量镜像流式打包为 tar 文件。
- **细粒度限流与出站代理**：提供基于真实客户端 IP 的令牌桶限流（IPv6 按 `/64` 统计）、IP 与仓库通配符黑白名单，以及可选上游 SOCKS5 代理。

#### 技术原理

HubProxy 以 Go 编译为无外部依赖的单二进制文件，通过流式 HTTP 反向代理避免在宿主机落盘大量镜像数据，结合内存级 Manifest 与认证 Token 缓存降低上游交互开销；前端以 Vue SPA 嵌入二进制内，并通过 `config.toml` 与环境变量实现统一配置管理。

#### 应用场景

- **个人与小团队自建全能加速站**：在单台具备良好国际网络连通性的轻量云主机上，一站式解决 Docker 镜像、GitHub 代码与 AI 模型下载难题。
- **离线内网环境镜像搬运**：无需在跳板机安装 Docker，直接通过 Web 面板打包所需容器镜像为 tar 离线包再导入隔离机房。
- **安全可控的团队共享代理**：借助 IP 黑白名单、仓库通配符白名单与令牌桶限流策略，防止自建代理被滥用耗尽服务器带宽。

#### 开源与使用说明

采用 MIT 开源协议。支持 Docker 多架构镜像一键部署（`docker run -d --name hubproxy -p 5000:5000 ghcr.io/sky22333/hubproxy`）或通过官方脚本安装至 `amd64`/`arm64` 主机（配置文件位于 `/etc/hubproxy/config.toml`）；生产环境建议绑定自有域名并配合 Caddy 或 Nginx 开启 HTTPS。

* 项目官网：https://docs.52013120.xyz/
* GitHub 仓库：https://github.com/sky22333/hubproxy

------------------------------------------------------------

<a id="curated-2026-dqzboy-docker-proxy"></a>
## Docker-Proxy – 零磁盘缓存且自带可视化面板的一键自建多仓库 Docker 代理

#### 简介

Docker-Proxy 是由 Go 反向代理后端（`go-proxy`）与 Web 管理面板（`hubcmdui`）组成的自建容器镜像加速与管理方案，支持一键部署 Docker Hub、GHCR、Quay、K8s、MCR、Elastic 与 NVCR 等多源仓库代理。服务采用零磁盘流式转发设计，支持配置上游账号凭证以拉取私有镜像并缓解官方匿名限流。

#### 核心功能

- **零磁盘缓存多源路由**：单进程按请求 Host 自动路由至多个主流公共 OCI 仓库，服务端自动完成 Bearer Token 鉴权并以流式转发，不占用本地磁盘。
- **HubCMD-UI 可视化运维面板**：提供 Web 端在线增删改 Registry 代理配置与热重载、镜像搜索、系统资源看板、客户端流量统计与阈值告警。
- **上游账号认证与访问控制**：支持绑定 Docker Hub 等上游账号密码以拉取私有镜像并提升拉取配额，同时支持单 IP 与 CIDR 网段黑白名单控制。
- **一键脚本与自动反代配置**：提供 `docker-compose.yaml` 与交互式安装脚本，可自动生成强校验管理令牌并可选集成 Nginx 或 Caddy 自动签发 HTTPS。

#### 技术原理

项目采用前后端分离架构：后端 `go-proxy`（Go 1.23+）将 OCI `/v2/` 数据面与管理 API 分离监听，启动期强制校验不少于 16 位的管理令牌；前端 `hubcmdui`（Node.js 18+）通过内网接口动态更新 YAML 并热重载，支持 amd64/arm64 部署。

#### 应用场景

- **小容量 VPS 自建镜像加速节点**：零磁盘缓存特性适合硬盘空间有限的海外轻量服务器，无需担心镜像层堆积撑爆存储。
- **团队私有与公共镜像统一代理**：在服务端集中配置上游账号凭证与 CIDR 白名单，让研发团队免去逐台主机登录配置并缓解 Docker Hub 匿名限流。
- **可视化流量监控与日常运维**：通过 HubCMD-UI 面板实时掌握带宽吞吐、镜像拉取趋势与代理状态，降低命令行改配置的出错率。

#### 开源与使用说明

采用 Apache-2.0 开源协议。需准备具备国际网络访问能力的服务器及域名，可通过下载仓库 `docker-compose.yaml` 执行 `docker compose up -d` 或运行内置一键部署脚本启动服务；首次登录 Web 管理面板后请务必修改默认管理员密码。

* 项目官网：https://docker-proxy-desc.vercel.app/
* GitHub 仓库：https://github.com/dqzboy/Docker-Proxy

------------------------------------------------------------

<a id="curated-2026-harbor"></a>
## Harbor – CNCF 毕业的企业级开源云原生容器镜像与 OCI 制品仓库

#### 简介

Harbor 是 CNCF 毕业的企业级开源云原生制品仓库，在开源 Distribution 之上扩展了镜像复制、代理缓存、漏洞扫描、身份认证与审计治理能力。它同时支持容器镜像与 Helm Chart 等 OCI 制品存储，能够帮助企业在靠近构建与运行环境的机房搭建安全可控的私有与镜像加速仓库。

#### 核心功能

- **策略化多仓库复制与同步**：支持按仓库、标签与过滤规则在多个镜像仓库实例间自动同步与失败重试，便于实现跨数据中心容灾与多云分发。
- **企业级身份与细粒度权限**：基于项目（Project）维度实现 RBAC 权限控制，原生集成 LDAP/AD 与 OIDC 单点登录，全面记录操作审计日志。
- **内置安全扫描与垃圾回收**：支持对接漏洞扫描器定期扫描镜像并阻断高危镜像部署，同时提供垃圾回收任务定期清理悬空 Manifest 与无引用 Blob。
- **图形控制台与完善 REST API**：提供直观的 Web 门户浏览检索制品，并开放带 Swagger UI 的 RESTful API 便于与企业 DevOps 平台集成。

#### 技术原理

Harbor 以 CNCF Distribution 为底层存储与分发核心，通过模块化适配器解耦复制驱动、OIDC/LDAP 认证与漏洞扫描器，全面通过 OCI Distribution 一致性测试；v2.15.0 起官方发布包提供 Cosign 密码学签名以保障完整性。

#### 应用场景

- **企业级私有镜像中心与内网加速**：在公司内网或混合云机房集中托管业务镜像与代理缓存上游公共镜像，提升集群拉取速度与供应链安全。
- **多地域与多云镜像自动分发**：利用策略复制将构建产物同步至不同云厂商或边缘机房的 Harbor 实例，降低跨地域拉取延迟。
- **合规审计与 DevSecOps 卡点**：结合漏洞扫描策略、RBAC 权限隔离与操作审计日志，满足金融、政务等场景的镜像准入与合规要求。

#### 开源与使用说明

采用 Apache-2.0 开源协议。Linux 宿主机可通过官方 Release 离线/在线安装包配合 Docker 与 Docker Compose 部署，Kubernetes 集群推荐使用官方 `harbor-helm` Chart 或 Harbor Operator 安装；下载安装器后可使用 Cosign 校验官方发布签名。

* 项目官网：https://goharbor.io/
* GitHub 仓库：https://github.com/goharbor/harbor

------------------------------------------------------------

<a id="curated-2026-dragonfly-p2p"></a>
## Dragonfly – CNCF 毕业的云原生 P2P 容器镜像与 AI 模型文件分发加速系统

#### 简介

Dragonfly 是 CNCF 毕业的开源云原生数据分发与加速系统，依托 P2P 点对点传输技术与可选的内容寻址文件系统，解决大规模集群中容器镜像、OCI 制品及大体积 AI/ML 模型文件拉取时的源站带宽瓶颈。项目已完成 Trail of Bits 第三方安全审计并随发布提供 SBOM，广泛服务于云原生与大模型推理集群。

#### 核心功能

- **P2P 点对点高速分发**：利用集群节点间的空闲内网带宽相互分片传输，显著降低对上游镜像仓库或对象存储的回源压力与下载耗时。
- **覆盖镜像与 AI 模型多类载荷**：除容器镜像与 OCI 制品外，原生面向大体积文件、AI/ML 模型权重、缓存、日志及依赖包分发场景优化。
- **可选内容寻址文件系统加速**：提供基于内容寻址的按需加载文件系统能力，进一步缩短超大 OCI 容器（含 AI 推理镜像）的冷启动时间。
- **云原生标准与供应链安全保障**：作为 CNCF 毕业项目，提供 Helm Chart（Artifact Hub）、SBOM 软件物料清单及第三方专业安全审计报告。

#### 技术原理

Dragonfly 基于分布式 P2P 调度与分块传输架构，将拉取请求拆分为内容寻址的数据块并在集群内节点间动态构建分发拓扑，避免海量节点同时回源导致的网络拥塞；配合内容寻址文件系统可将镜像层按需读取映射至容器运行时，加速大体积镜像启动。

#### 应用场景

- **大规模 K8s 集群镜像冷启动**：在数百至数千节点同时扩缩容或发布大型容器镜像时，消除中心镜像仓库带宽打满与拉取超时问题。
- **AI 推理与训练节点大模型分发**：在多机多卡 GPU 集群中通过 P2P 高效分发数十 GB 级大模型权重与容器环境，缩短扩缩容就绪时间。
- **跨地域与高并发文件同步**：在数据中心内部加速大型构建产物、依赖缓存与离线数据包的批量分发。

#### 开源与使用说明

采用 Apache-2.0 开源协议。支持通过 Artifact Hub 提供的官方 Helm Chart 快速部署至 Kubernetes 集群并与 containerd/Docker 等运行时集成，详细架构配置、安装步骤与版本发布资产可参考官方文档站 `d7y.io`。

* 项目官网：https://d7y.io/
* GitHub 仓库：https://github.com/dragonflyoss/dragonfly

------------------------------------------------------------

<a id="curated-2026-spegel"></a>
## Spegel – 面向 Kubernetes 集群的无状态本地 P2P OCI 镜像缓存代理

#### 简介

Spegel（瑞典语意为“镜子”）是一款专为 Kubernetes 设计的无状态集群本地 OCI 镜像缓存代理（Registry Mirror）。它无需单独部署持久化中心存储或复杂配置，即可把集群中各节点已拉取的外部镜像共享为本地镜像缓存，帮助集群规避 Docker Hub 等外部仓库限流与故障，并加速 Pod 启动。

#### 核心功能

- **零配置本地镜像复用**：自动将集群各节点已有容器镜像作为本地 Mirror 对外提供，新调度节点优先从集群内拉取而无需重复访问外网。
- **规避外部限流与源站宕机**：在 Docker Hub 触发拉取速率限制或外部镜像仓库临时不可用时，仍可依靠集群内节点已有缓存完成 Pod 调度。
- **降低集群公网出站流量**：同一镜像仅需从外部拉取一次即可在集群内复用，显著减少云环境公网 egress 流量费用与跨区传输消耗。
- **轻量化边缘节点友好**：无状态架构不引入沉重数据库或独立对象存储，特别适合资源受限的边缘计算节点与自建家庭实验集群。

#### 技术原理

Spegel 以 DaemonSet 形式部署在 Kubernetes 节点上，直接复用宿主机容器运行时（如 containerd）本地已有的 OCI 镜像存储，并通过集群内点对点发现与本地 Registry Mirror 接口响应拉取请求，在不增加额外中心化状态存储的前提下实现去中心化镜像缓存。

#### 应用场景

- **Kubernetes 规避 Docker Hub 限流**：多节点集群频繁扩容或滚动更新时，通过集群内缓存直接避免 `toomanyrequests` 限流报错。
- **边缘计算与弱网集群部署**：在带宽受限或公网不稳定的边缘机房中提升节点镜像拉取效率，保障业务弹性恢复。
- **自建集群与云成本优化**：降低云厂商 Kubernetes 集群拉取跨区/公网镜像产生的出站流量开销并加快 Pod 启动速度。

#### 开源与使用说明

采用 MIT 开源协议。面向 Kubernetes 集群部署，可参考官方文档站的 Getting Started 指南配置容器运行时镜像加速源并完成安装；官方注明其 API 仍处于持续演进中，生产大规模使用前建议结合集群版本充分验证。

* 项目官网：https://spegel.dev/
* GitHub 仓库：https://github.com/spegel-org/spegel

------------------------------------------------------------

<a id="curated-2026-skopeo"></a>
## Skopeo – 免守护进程、无需 Root 权限的跨仓库 OCI 容器镜像搬运与同步工具

#### 简介

Skopeo 是由 Podman 容器工具生态维护的命令行容器镜像操作工具，无需运行 Docker 守护进程（Daemon）也无需 Root 权限，即可直接操作远程与本地 OCI/Docker v2 镜像仓库。它支持不拉取镜像即可查看远程元数据、跨仓库无特权复制镜像，以及将外部镜像批量同步至离线内网仓库。

#### 核心功能

- **远程镜像免拉取元信息检查**：通过 `skopeo inspect` 直接读取远程仓库的 Manifest、标签列表、架构、环境变量与分层信息，不占用本地磁盘空间。
- **多存储后端跨仓库直接复制**：支持在 Docker/OCI 远程仓库、Podman/CRI-O `containers-storage`、Docker Daemon、本地目录与 OCI 布局目录之间直接复制镜像。
- **离线与隔离环境批量同步**：内置 `skopeo sync` 命令，可将外部公开仓库镜像批量同步至本地目录或内部私有仓库，专为离线（Air-gapped）部署优化。
- **无 Daemon 与安全凭据管理**：大部分操作无需 Root 权限与守护进程，原生兼容 `skopeo/podman/docker login` 凭据配置及自定义 TLS 证书。

#### 技术原理

Skopeo 基于 Go 与 `containers/image` 实现，直接通过 Docker Registry HTTP API V2 与 OCI 布局规范操作 `docker://`、`oci:`、`dir:` 与 `containers-storage:` 等后端，绕过守护进程完成流式复制与元数据校验。

#### 应用场景

- **自建私有仓库镜像定时搬运**：在具备外网的跳板机上使用 `skopeo copy` 或 `skopeo sync` 将海外仓库镜像直接同步至国内私有仓库。
- **CI/CD 无特权镜像发布**：在无 Docker-in-Docker 特权的容器化流水线中安全完成跨仓库镜像复制、重打标签与清理操作。
- **隔离机房离线介质交付**：先同步远程仓库镜像到本地目录或归档文件，再通过物理介质导入内网 Harbor 等私有镜像仓库。

#### 开源与使用说明

采用 Apache-2.0 开源协议。无独立官网，官方源码仓库与 `quay.io/skopeo/stable` 容器镜像为上游发布源，也可通过各 Linux 发行版包管理器或 Homebrew 安装；使用 `skopeo copy`、`skopeo inspect` 与 `skopeo sync` 即可在命令行操作镜像。

* GitHub 仓库：https://github.com/podman-container-tools/skopeo

------------------------------------------------------------

<a id="curated-2026-unregistry"></a>
## Unregistry – 基于 SSH 增量传层、免外部仓库直推 Docker 镜像到远程主机

#### 简介

Unregistry 是一款轻量级容器镜像仓库与 Docker CLI 插件（`docker pussh`），可直接利用远程服务器 Docker 守护进程的 containerd 镜像存储收发镜像。无需配置 Docker Hub、私有仓库或暴露公网端口，一条命令即可通过 SSH 隧道将本地构建的镜像以增量仅传缺失层的方式直推至目标服务器。

#### 核心功能

- **免外部仓库一键直推远程主机**：通过 `docker pussh myapp:latest user@server` 直接把本地镜像送到远端服务器，省去注册公共仓库或运维私有 Registry 的成本。
- **仅传输缺失层的增量同步**：相比 `docker save | ssh docker load` 每次全量传输，Unregistry 借助标准 push 协议只传输远端尚未存在的镜像层，体验类似镜像版 rsync。
- **基于 SSH 隧道零暴露端口**：通过标准 OpenSSH 隧道转发临时本地端口，无需在远端服务器开放额外公网端口或维护独立 SSL 证书与鉴权体系。
- **原生复用 containerd 镜像存储**：在启用 Docker containerd 镜像存储后，推送完成的镜像直接可用且不产生双份磁盘冗余，也可在离线环境预先加载镜像运行。

#### 技术原理

执行 `docker pussh` 时，插件经 SSH 隧道在远端临时启动挂载 `containerd.sock` 的 Unregistry 容器，将远端端口转发至本地后走标准 `docker push` 仅传缺失层，完成后自动停止容器并关闭隧道。

#### 应用场景

- **海外或内网单机快速发版**：本地构建 Docker 镜像后绕过缓慢或不稳定的外部镜像仓库，直接增量推送至目标 Linux 服务器运行。
- **私有业务代码安全部署**：不想将闭源业务镜像托管到第三方公共仓库，也不愿额外维护一套独立 Harbor 集群的中小型团队部署。
- **低带宽服务器频繁迭代**：在基础镜像层不变、仅业务代码层变更的高频迭代中，大幅减少每次发版的网络上传时间。

#### 开源与使用说明

采用 Apache-2.0 开源协议。本地需 Docker 19.03+（支持 CLI 插件）与 OpenSSH 客户端，远端需安装 Docker 并允许免密运行 `docker`；macOS/Linux 可通过 Homebrew（`brew install psviderski/tap/docker-pussh`）或直接下载脚本至 `~/.docker/cli-plugins/docker-pussh` 安装，Windows 可在 WSL 2 中使用。

* 项目官网：https://uncloud.run
* GitHub 仓库：https://github.com/psviderski/unregistry

------------------------------------------------------------

**[⬆ 返回README目录](../README.md#目录)**
**[⬆ Back to Contents](../README-EN.md#contents)**

### 📱 关注微信公众号「汀丶人工智能」
🔥 精选AI前沿资讯 | 📚 深度技术解读 | 💡 实战案例分享

### 🤝 欢迎加入AI Compass知识星球
🎯 **更深入的内容** - 独家教程、项目实战、面试指导  
⚡ **更高的更新频率** - 高频资讯推送、专家答疑、技术交流  
🎁 **限时优惠** - 与数千名AI学习者一起成长！
  * [AI Compass知识星球](https://t.zsxq.com/Tj1eS)
  * [🎫 AI Compass知识星球优惠券](https://github.com/tingaicompass/AI-Compass/blob/main/picture/minor/KnowledgePlanet.md)
>星球支持三天内免费退款，请放心订阅。

<table>
<tr>
<td width="50%" valign="top">

## 💬技术博客
* [CSDN](https://blog.csdn.net/sinat_39620217?type=blog)  
* [掘金](https://juejin.cn/user/4020284493662029)
* [知乎](https://www.zhihu.com/people/tingaicompass)
* [公众号](https://github.com/tingaicompass/AI-Compass/blob/main/picture/main/wx.png)
* [知识星球](https://github.com/tingaicompass/AI-Compass/blob/main/picture/minor/KnowledgePlanet.md)

</td>
<td width="50%" valign="top">

## 📍社交媒体
* [头条📬](https://www.toutiao.com/c/user/token/CibMhQp-m54oOK09Qr2b5hQaP30wkHS5nRQOGBe-PwCC_p4ghUbm5hpJCjwAAAAAAAAAAAAAUUwQm6LbwA-37JcemsBc23fijN_PItOikm6q7g3_xBr860PDUFC3GT2sdcuu5AvqCbEQwpqlDhjDxYPqBCIBAxiuxzM=/)
* [抖音🎶](https://www.douyin.com/user/MS4wLjABAAAAueWcVIwx8wFDrY8bOM5i5Ex_habndHvNSksmgDotgKE)
* [小红书📕](https://www.xiaohongshu.com/user/profile/605c395e000000000100108b)

</td>
</tr>
</table>
