# 第15轮预算授权与启动（2026-12-07）

用户明确要求按方案快速调整预算并启动真实科研。本次只调整预算准入、资源参数及CPU程序计数，不重构已验收的GPU干预或重复Stage1。

- 历史基线：700次调用、$1017最坏费用预留，原授权713次/$1043。
- 新轮：traffic-astra-15，继承traffic-sol-14和共享traffic-w000-01。
- 新授权：120次API/$240最坏预留；固定累计边界820次/$1257。
- 资源：120分钟墙钟、15分钟收尾、120决策、160组Forward、200CPU程序、48候选及48评价。
- 模型：ducc_cli / gpt-6.2-astra / effort=max；不回退，首个科研请求同时验证服务。
- 数据：Research1024研究、Fast128选模，Validation封闭。

最小实现：在原requests.sqlite3新增轮次授权记录并追加累计授权；历史请求、预留、报告费用和失败不修改。相同round_id的授权操作幂等，额度/资源不一致则拒绝，同轮时钟继续沿用。实时入口读取原账本当前授权，旧配置上限不再硬编码为未来轮次正确性条件。没有明确新轮授权则不能自动续轮。

CPU-only程序只预扣programs，不再误扣Forward；多图多模块捕获仍按一组Forward扣费，失败保留预扣，实际GPU调用独立计数。

定向零付费回归：77 passed，3项无关真实namespace测试未运行。覆盖历史记录保留、新轮完整容量、并发幂等授权、同轮不可续额度/墙钟、耗尽边界、CPU程序及多图反馈分组。没有执行完整389项套件或付费冒烟。

启动前真实历史表指纹（ORDER BY rowid，紧凑UTF-8 JSON SHA256）：

- requests，700行：002b787e188bfda84db33dd2eefc8095252d069e175be64077f0b8b139c98a4d
- attempts，700行：abfeb6914e34356b5526a23e3fc8ad21847e57aeb1c4538d2e47077a6d499c07
- accounting，308行：d29171961fd4bc78ec8ad2f1ec6ceea5c94f7f0fe60bf4e07db71ed3b09ebe63

实际授权及运行证据位于：

- .runtime/traffic-twohour/traffic-astra-15/round-authorization.json
- .runtime/traffic-twohour/traffic-astra-15/heartbeat.json
- .runtime/traffic-twohour/traffic-astra-15/traffic-astra-15.log
- traffic-research/traffic-astra-15/prompt-manifest.json
- traffic-research/traffic-astra-15/status.json
- traffic-research/traffic-astra-15/round-report.json（结束后）

本次范围为启动一轮，不自动扩费或续轮；科研机制、编辑方法和P/R收益以实际后续结果为准。

## 实际启动验收

- supervisor PID 7729，research PID 7744，后台独立运行。
- 真实账本上限已为820次/$1257，授权后历史requests/attempts/accounting三表旧行指纹全部相同。
- 原轮时钟started_unix=1796653878.4462938，7200秒墙钟、900秒收尾；资源计数从零开始。
- input-contract确认cuda:3、Research1024契约、Fast128清单、全网络自主探索及上述固定额度。
- 首个真实请求traffic-astra-15-d0000已done，返回model=gpt-6.2-astra；实际requested effort为max。
- 首笔API报告费用$0.256955，prompt_tokens=48451，completion_tokens=588。
- 首次决策读取read_data_artifact、history、prediction_status，聚焦W088的Neck收益及候选竞争解释，准备GPU反事实；不是新的因果结论或性能提升。
- 首次验收时第二个真实请求正在执行。未另付费冒烟，未重新Stage1、未重放第14轮未知超时请求。
- 既有cuDNN环境保护在首次加载时使用bundled库重新执行同一进程，在科研轮初始化前完成；未发生API重发或轮次额度重置。
