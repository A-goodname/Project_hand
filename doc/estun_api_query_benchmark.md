# ESTUN Python API 位姿查询测速

## 接口与手册

本机资料：`D:\Downloads\EstunDoc\pythonApi`、`CodroidSDK使用说明20250106(1).pdf`、`【埃斯顿酷卓】S系列用户手册SGS版CN20250506.pdf`。

SDK 手册 PDF 第 48–52 页给出 `getJointPosition`、`getCartPosition`，通过 `ws://192.168.101.100:9000` 发送 `common/getCurAPos`、`common/getCurCPos`。用户手册 PDF 第 168 页（印刷页 150）说明 CRP 的 GetCurAPos、GetCurCPos。两份手册均未给出这两个接口的最高频率或内部位置刷新周期。

`pythonApi/CodroidApi.py` 第 753、782 行的接口发送请求后等待 Future 完成。`timeout=30` 为超时秒数。`Request.py` 的 100 ms sleep 用于超时检查，正常回复收到后立即完成 Future。

提供的 Python 接口使用 `{float(...), ...}` 构造返回值，实际为 set，会丢失轴序和重复数值。测速脚本通过项目内的 `estun_sdk` 使用官方 JSON 报文，保留原始回复，并按字段名访问六轴与 TCP。当前 TCP 回复中的附加轴、构型字段存在异常大值。测速校验六关节和 xyzabc，附加字段保留原文供核查。

## 本机只读测试

从项目根目录执行：

```powershell
& 'D:\Environment\miniconda\envs\Proj\python.exe' -u '.\Orchestrator\estun_api_query_benchmark.py'
```

依赖 `websocket-client`。脚本顺序测试 TCP 单查、六关节单查、两项连续查询、20 ms 目标周期的两项连续查询。每档 100 组，最多一个请求在途。仅发送两个查询 action，连接超时或非法回复后记录错误并退出。

每次请求记录编号、完整请求与回复、本地带时区时间、Unix 纳秒和 perf_counter_ns。间隔、耗时采用单调时钟；Windows 墙钟可能连续返回相同值。控制器返回的 `time` 或 `timestamp` 保留原值，采样时刻语义和与 PC 时钟的偏差单独核实。

2026-11-27 10:49（UTC+8），静止工况、独立查询进程，600 次请求成功，400 组完成：

| 查询方式 | 平均组耗时 | 平均发起间隔 | 实测组频率 | 最大组耗时 |
|---|---:|---:|---:|---:|
| TCP xyzabc | 4.82 ms | 4.82 ms | 207.4 Hz | 6.64 ms |
| 六关节角 | 4.83 ms | 4.85 ms | 206.8 Hz | 14.40 ms |
| 六关节角后查 TCP | 10.66 ms | 10.65 ms | 93.9 Hz | 18.21 ms |
| 两项连续查询，目标周期 20 ms | 12.28 ms | 20.78 ms | 48.1 Hz | 19.02 ms |

最后一档按每组起点计算剩余等待时间，Windows sleep 和调度使周期略大于 20 ms；最大组起始间隔为 25.69 ms。两个接口顺序读取，保留各自的时间戳。上述频率描述本次 API 响应吞吐量，设备内部新样本刷新频率需在运动采集时核实。

日志：`logs/estun_api_benchmark_20261127_024935_530109Z.jsonl`。当前控制器回复使用 `time` 字段，不能直接与 PC 时间相减计算网络延迟。

同日 10:54（UTC+8）通过 `estun_sdk` 复测，600 次请求全部成功。TCP 单查 209.3 Hz，六关节单查 222.7 Hz，两项连续查询 93.0 组/秒，20 ms 目标周期 48.2 组/秒。日志见 `logs/estun_api_benchmark_20261127_025415_241815Z.jsonl`。

## 接入 HandOnly

现有 8810 CRP 并行反馈仍按原方式运行。官方 9000 API 可作为独立 Python 采集路径，省去 CRP 中读取、格式化和发送反馈的指令。下一步在倒水运行期间复测 20 ms 周期，统计最大间隔、超时、实际值变化及控制过程负载，再决定采用哪条采集路径。
