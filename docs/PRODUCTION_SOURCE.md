# DeepSeek 1214 · 2026-12-24 线上源码

双机在服版本对应 `85781d4fbb1751673b66e5ca1b55d3fcdda44c32`，采用 LFV9 和四路 K 分块。
后续合入的 FP8 Markov、可选 Split-KV 与 opt26 在 `main` 上。本次核对未切换服务。

## 从在服版本修改

```sh
git fetch origin --tags
git worktree add -b fix/paired ../flux-paired refs/tags/production/deepseek-1214-a788c00e
cd ../flux-paired
git rev-parse HEAD
moon build cmd/deepseek_service --target native --release --deny-warn
```

入口在 `cmd/deepseek_service`，内核在 `kernels/deepseek_v41_decode`。
在 Linux CUDA 构建机上，用本机可执行的导出程序检查设备模块。

```sh
out=$(mktemp -d)
exe=_build/native/release/build/cmd/deepseek_service/deepseek_service.exe
"$exe" export "$out/decode.cu"
nvcc -O3 -std=c++17 -arch=sm_121a -cubin --ptxas-options=-v "$out/decode.cu" -o "$out/decode.cubin"
sha256sum "$out/decode.cubin"
```

## 验证范围

本次从标签源码重建的服务程序与设备模块均匹配两台在服机器。
下面的第一项是 **AArch64 部署程序**，上面的本机导出程序只用于生成 CUDA 源码。

```text
a788c00e7f996eaf4022033cd4796c303d3591cdf311d0038f55d0bf85deb8de  deepseek_service
111d32992013c976fe419e89d783541f7dd09e1e79574c9d713f0c832ebf2e07  decode.cubin
```

设备模块使用 CUDA 13.1.115。保留 `--ptxas-options=-v`，编译选项写入了 ELF 元数据，
去掉这个参数会改变文件摘要。主程序复核沿用了原发布的部分原生链接对象，包括 LunaCake 桥接、RoCE 和运行库，
并对齐了原构建路径及链接顺序。只检出源码可以继续开发，完整复现二进制还依赖该构建环境。
标签不含生产权重、运行时配置或生产访问凭据。修改后将修复提交合入 `main`，
按 [LunaNexa 发布流程](https://github.com/vectie/lunanexa/blob/main/docs/PAIRED_RUNTIME_RELEASE.md) 成组验证两端。
