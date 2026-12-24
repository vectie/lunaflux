# DeepSeek 1214 · 2026-12-25 线上源码

双机在服 opt45 对应 `9b354c0ecf190407e79169d54e17435517d56e1f`，HB5、HB6 和 HB8 Down 预取深度均为 4。
启用 FP8 Markov、BF16 KV、Split-KV 和共享专家预取。保留 8 路、512K 输入与共享 KV。
[同题对照与选择依据](DEEPSEEK_1214_HB6_DOWN_20261225.md)记录了只缩短 HB6 的实验。补丁未进入在服版本。

## 从在服版本修改

```sh
git fetch origin --tags
git worktree add -b fix/paired ../flux-paired refs/tags/production/deepseek-1214-43bc7256
cd ../flux-paired
git rev-parse HEAD
moon build cmd/deepseek_service --target native --release --deny-warn
```

入口在 `cmd/deepseek_service`，内核在 `kernels/deepseek_v41_decode`。
在 Linux CUDA 构建机上，用本机可执行的导出程序检查设备模块。

```sh
out=$(mktemp -d)
exe=_build/native/release/build/cmd/deepseek_service/deepseek_service.exe
exe="$PWD/$exe"
(cd "$out" && "$exe" export opt45.cu && nvcc -O3 -arch=sm_121a -cubin -Xptxas=-v -o opt45.cubin opt45.cu)
sha256sum "$out/opt45.cubin"
```

## 验证范围

在 .191 的 `lf-opt45-1214-0252` 构建并保留了本次发布的两个文件。双机进程的程序摘要、服务配置和内核均与原版 opt45 的[实测文件](DEEPSEEK_1214_OPT45_20261225.json)对应。
第一项是 **AArch64 部署程序**，上面的本机导出程序只用于生成 CUDA 源码。复现部署程序还需对应的交叉编译与原生链接环境。

```text
43bc7256a0b13023b782e055879f041cb1c5659d0971a5aa71203cd3f2717658  opt45-serve
e844228b100786578b638602500e974e3c7791b63da714c54b7bcdb7c8b884f2  opt45.cubin
```

## 2026-12-24 回滚版本

标签 `production/deepseek-1214-a788c00e` 对应 `85781d4fbb1751673b66e5ca1b55d3fcdda44c32`。以下编译参数和校验记录仅适用于回滚版。旧 KV 目录与新版本分离。

```text
a788c00e7f996eaf4022033cd4796c303d3591cdf311d0038f55d0bf85deb8de  deepseek_service
111d32992013c976fe419e89d783541f7dd09e1e79574c9d713f0c832ebf2e07  decode.cubin
```

设备模块使用 CUDA 13.1.115。保留 `--ptxas-options=-v`，编译选项写入了 ELF 元数据，
去掉这个参数会改变文件摘要。主程序复核沿用了原发布的部分原生链接对象，包括 LunaCake 桥接、RoCE 和运行库，
并对齐了原构建路径及链接顺序。只检出源码可以继续开发，完整复现二进制还依赖该构建环境。
标签不含生产权重、运行时配置或生产访问凭据。修改后将修复提交合入 `main`，
按 [LunaNexa 发布流程](https://github.com/vectie/lunanexa/blob/main/docs/PAIRED_RUNTIME_RELEASE.md) 成组验证两端。
