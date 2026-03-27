# SuperKernel plog 定位能力

## 异常/超时 定位

### 功能说明

为便于定位异常和超时等问题，SuperKernel 在运行过程中会将SuperKernel内子算子相关信息记录到plog日志中。当SuperKernel内部算子执行异常时，用户可结合ERROR级别的日志报错信息与子算子符号信息，定位到发生异常的SuperKernel及其内部具体子算子，从而快速定界融合后的具体算子。

### 定位方法
当执行报错时，可按如下方法进行定位：
1. 在plog中搜索关键字```fault kernel_name=te_superkernel```, 定位到发生异常的SuperKernel。通过该关键字可以搜索出异常SuperKernel的```kernel_name```、```stream_id```、```task_id```等信息。

2. 继续搜索同一时间点附近的```kernel_info_colletor```或```symbol name```相关日志。通过这些关键字可以搜索出SuperKernel内部具体子算子的符号名，例如```te_rmsnorm_xxx```，从而定位到SuperKernel内实际报错的子算子。

结合异常SuperKernel名称与子算子符号名，可完成“先定位异常Superkernel，再定位Superkernel内具体子算子”的两级定界，快速缩小问题范围。
> 设置日志等级参考：[日志级别设置](https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/logreference/logreference_0008.html)<br/>
> 设置日志落盘路径参考：[日志落盘路径设置](https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/envvar/envref_07_0120.html)<br/>
> 日志打印到终端参考：[日志打屏设置](https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/envvar/envref_07_0121.html)


### 定位案例
例如，以下日志首先表明某个SuperKernel执行失败：
```
[ERROR] RUNTIME():2025-12-12-09:52:00.111.683 [davinci_kernel_task.cc:1419]3519293 PrintErrorInfoForGavinciTask:[DFX_INFO]Aicore kernel execute failed, device_id=0, stream_id=1981, report_stream_id=1473, task_if=39, flip_num=0, fault kernel_name=te_superkernel_63e48f15d6d63ba236794a1fce1bc2501b97c5397059f5d50c5e0c4a2f36c47000d1c99b7603ac01aff2d53b094aafe52b336ee2df8a989ee5e1a3f657414407_static_bin, fault kernel info ext=te_superkernel_63e48f15d6d63ba236794a1fce1bc2501b97c5397059f5d50c5e0c4a2f36c470, program id=145, hash=10067875628087016158.
```
上述日志中，报错发生在一个名为te_superkernel_xxx的SuperKernel中。
继续查看同一时刻附近日志，可进一步定位到SuperKernel内部子算子信息：
```
[ERROR] IDEDD(3517272,python3):2025-12-12-09:52:00.111.683 [kernel_info_collector.cpp:523] coreId=36, coreType=1, startPC=0x12c042809118, currentPC=0x12c042818a8c, offset=0x18a8c, symbol name=te_rmsnorm_xxx midle_split1, symbol size=57e4, symbol offset=18a00
[ERROR] IDEDD(3517272,python3):2025-12-12-09:52:00.111.683 [kernel_info_collector.cpp:523] coreId=36, coreType=1, startPC=0x12c042809118, currentPC=0x12c042818a8c, offset=0x18a8c, symbol name=te_rmsnorm_xxx midle_split1, symbol size=57e4, symbol offset=18a00
```
其中，```symbol name=te_rmsnorm_xxx```即为SuperKernel内部异常的子算子。
因此，用户可先通过```fault kernel_name确认异常SuperKernel，再通过symbol name快速定位到SuperKernel内具体报错算子。
