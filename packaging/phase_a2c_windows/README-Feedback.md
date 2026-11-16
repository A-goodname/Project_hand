# HandOnly Windows 数据采集补充包

本补充包叠加到已解压的 `PhaseA2C-Windows.zip`。把补充包内 `PhaseA2C-Windows` 的内容复制到原包同名目录，覆盖 `Orchestrator/estun_phase_a2c_handle.py`，保留原包的配置、依赖、模型和标定。

在原包根目录启动 Python：

```powershell
python -u .\Orchestrator\estun_phase_a2c_handle.py --capture-feedback
```

等 `192.168.101.96:8080` 和 `192.168.101.96:8810` 均监听后，在示教器导入 `doc/controller_exports/PhaseA2C-HandleOnly-ParallelFeedback.crp`，执行工程校验，从原示教检测起点运行 `main1`。控制主流程使用 8080，机械臂的并行副任务使用 8810。灵巧手采集和控制共享当前配置的 COM4。

每轮写出同名的 `logs/phase_a2c_handle_*.log` 和 `logs/phase_a2c_handle_*.feedback.jsonl`。反馈日志包含机械臂实际 TCP 和六关节角、灵巧手十轴实际位置、串口原始帧和 PC 时间。D435i 仍在 Phase B 结束后关闭，整轮录像待接入。

补充包附有 ESTUN 静止双路 CRP、19 ms 静止测试变体、Python 接收和灵巧手只读复测工具。现场实测结果、异常码及数据要求见 [采集文档](doc/phase_a2c_data_collection.md)，静止复测见 [ESTUN Socket 试验](doc/estun_pose_socket_test.md)。
