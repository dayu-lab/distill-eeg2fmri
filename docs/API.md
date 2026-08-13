# NATVIEW DistilledE2fNet 算法服务接口说明

版本：`v1.1-production`
用途：后端调用 NATVIEW DistilledE2fNet，将预处理 EEG 转换为单帧或动态 fMRI 预测。
接口边界：算法服务负责输入校验、训练一致的归一化、GPU 推理和基础结果导出；业务后端负责上传、鉴权、任务管理、存储和向前端转发。

## 1. 关键约束

- 推理阶段只需要 EEG，不调用 TRIBE。TRIBE 仅在训练阶段作为教师辅助信号。
- NATVIEW 预处理 EEG 单样本形状为 `[20, 61, 249]`。
- NATVIEW EEG 序列形状为 `[T, 20, 61, 249]`。
- 模型输出单个 fMRI 体形状为 `[30, 64, 64]`，数组轴顺序为 `DHW`。
- 动态输出形状为 `[T, 30, 64, 64]`。
- 输入和输出数组均使用 `float32`，不得包含 `NaN` 或 `Inf`。
- EEG 归一化必须使用模型检查点保存的训练集 `eeg_min/eeg_max`，禁止按上传文件重新拟合。
- 输出空间为模型配置指定的 MNI 公共空间；空间名称、仿射矩阵和参考模板必须随模型版本固定。
- `sample_time_seconds` 优先从 H5 读取；不存在时才允许由请求中的 `tr_seconds` 和 `first_sample_seconds` 生成。
- 生产部署固定使用 `model_id=natview-distilled-e2fnet-prod-v1`。该模型以5折最佳轮次的中位数（9轮）作为固定训练轮数，在完整开发集上重新训练；5-fold检查点仅用于实验评估。

## 2. 服务地址与通用规则

建议算法服务内部地址：

```text
http://distilled-e2fnet:8000
```

通用请求头：

```http
X-Request-ID: <UUID，可选>
Idempotency-Key: <UUID，创建任务时建议提供>
```

通用响应字段：

```json
{
  "request_id": "f2ce...",
  "api_version": "v1",
  "model_id": "natview-distilled-e2fnet-prod-v1"
}
```

除健康检查外，业务后端不应将算法服务直接暴露到公网。

## 3. 接口清单

| 方法 | 路径 | 用途 | 调用方式 |
|---|---|---|---|
| `GET` | `/health` | 进程存活检查 | 同步 |
| `GET` | `/v1/model-info` | 查询模型输入输出契约 | 同步 |
| `POST` | `/v1/predictions/window` | 单 EEG 样本预测 | 同步 |
| `POST` | `/v1/predictions/sequence` | 完整动态 EEG 序列预测 | 异步 |
| `GET` | `/v1/jobs/{job_id}` | 查询动态任务状态 | 同步 |
| `POST` | `/v1/jobs/{job_id}/cancel` | 取消排队或运行任务 | 同步 |
| `GET` | `/v1/jobs/{job_id}/files/{file_path}` | 下载预测产物 | 流式下载 |

## 4. 健康检查

### `GET /health`

成功响应：

```json
{
  "status": "ok",
  "device": "cuda:0",
  "model_loaded": true,
  "model_id": "natview-distilled-e2fnet-prod-v1",
  "api_version": "v1"
}
```

健康检查只表示服务可用，不表示某个上传文件有效。

## 5. 模型信息

### `GET /v1/model-info`

成功响应：

```json
{
  "model_id": "natview-distilled-e2fnet-prod-v1",
  "model_family": "DistilledE2fNet",
  "teacher_used_at_inference": false,
  "input": {
    "single_shape": [20, 61, 249],
    "sequence_shape": [null, 20, 61, 249],
    "dtype": "float32",
    "supported_files": [".npy", ".npz", ".h5"],
    "h5_dataset": "eeg"
  },
  "output": {
    "single_shape_dhw": [30, 64, 64],
    "sequence_shape_tdhw": [null, 30, 64, 64],
    "dtype": "float32",
    "space": "MNI152NLin2009cAsym"
  },
  "normalization": {
    "method": "training_min_max",
    "parameters_from_checkpoint": true
  }
}
```

后端启动时应读取该接口并检查前端文案、允许的扩展名和形状是否一致。

## 6. 单窗口预测

### `POST /v1/predictions/window`

请求类型：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `eeg` | file | 是 | `.npy`、单数组 `.npz` 或含 `eeg` 数据集的 `.h5` |
| `sample_index` | integer | 否 | 文件为 `[T,20,61,249]` 时选择样本，默认 `0` |
| `model_id` | string | 否 | 未提供时使用服务默认生产模型 |
| `render` | string | 否 | `none`、`mosaic` 或 `all`，默认 `mosaic` |

允许的输入：

```text
NPY/NPZ: [20,61,249] 或 [T,20,61,249]
H5:      eeg=[T,20,61,249]
```

成功响应：

```json
{
  "request_id": "f2ce...",
  "status": "completed",
  "model_id": "natview-distilled-e2fnet-prod-v1",
  "input": {
    "sample_index": 0,
    "feature_shape": [20, 61, 249]
  },
  "prediction_shape_dhw": [30, 64, 64],
  "sample_time_seconds": 10.5,
  "artifacts": {
    "volume_npy": "/v1/results/f2ce/fmri_prediction_dhw.npy",
    "volume_nifti": "/v1/results/f2ce/fmri_prediction.nii.gz",
    "slice_mosaic": "/v1/results/f2ce/fmri_all_slices.png"
  },
  "teacher_used_at_inference": false
}
```

该接口用于调试、单帧展示和实时采集的滑动窗口预测，不适合一次处理完整视频任务。

## 7. 动态序列预测

### `POST /v1/predictions/sequence`

该接口是网页生成动态脑图的主要接口。请求类型：`multipart/form-data`。

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `eeg` | file | 是 | 推荐 H5；也支持 `[T,20,61,249]` 的 NPY/NPZ |
| `start_index` | integer | 否 | 起始样本，默认 `0` |
| `end_index` | integer | 否 | 结束样本，不包含该索引，默认序列末尾 |
| `stride` | integer | 否 | 时间下采样步长，默认 `1` |
| `tr_seconds` | number | 条件必填 | H5 无 `sample_time_seconds` 时必填 |
| `first_sample_seconds` | number | 否 | H5 无时间轴时默认 `0` |
| `model_id` | string | 否 | 生产模型版本 |
| `render` | string | 否 | `none`、`slices`、`surface` 或 `all`，默认 `all` |
| `movie_format` | string | 否 | `mp4`、`gif` 或 `both`，默认 `mp4` |

建议 H5 最小结构：

```text
eeg                  float32 [T,20,61,249]
sample_time_seconds  float64 [T]              # 推荐
affine               float64 [4,4]            # 推荐
brain_mask           uint8   [30,64,64]        # 可选
```

提交成功返回 `202 Accepted`：

```json
{
  "request_id": "91a2...",
  "job_id": "job_20260813_91a2",
  "status": "queued",
  "model_id": "natview-distilled-e2fnet-prod-v1",
  "status_url": "/v1/jobs/job_20260813_91a2",
  "estimated_samples": 125
}
```

后端应轮询 `status_url`；推荐间隔为 1 至 2 秒。后续可增加 SSE/WebSocket，但不是第一版必需项。

## 8. 任务状态

### `GET /v1/jobs/{job_id}`

任务状态枚举：

```text
queued -> validating -> running -> rendering -> completed
                                  \-> failed
queued/running -> cancelled
```

运行中响应：

```json
{
  "job_id": "job_20260813_91a2",
  "status": "running",
  "progress": {
    "stage": "inference",
    "completed_samples": 64,
    "total_samples": 125,
    "percent": 51.2
  }
}
```

完成响应：

```json
{
  "job_id": "job_20260813_91a2",
  "status": "completed",
  "model_id": "natview-distilled-e2fnet-prod-v1",
  "input_shape_ticf": [125, 20, 61, 249],
  "prediction_shape_tdhw": [125, 30, 64, 64],
  "sample_time_seconds": {
    "file": "sample_time_seconds.npy",
    "count": 125,
    "first": 10.5,
    "last": 270.9
  },
  "space": "MNI152NLin2009cAsym",
  "artifacts": {
    "volume_npy": "fmri_prediction_tdhw.npy",
    "volume_4d_nifti": "fmri_prediction_4d.nii.gz",
    "sample_times": "sample_time_seconds.npy",
    "slice_movie_mp4": "fmri_slices.mp4",
    "slice_movie_gif": "fmri_slices.gif",
    "left_surface_values": "surface/left_surface_values_tn.npy",
    "right_surface_values": "surface/right_surface_values_tn.npy",
    "left_surface_movie": "surface/left_lateral.mp4",
    "right_surface_movie": "surface/right_lateral.mp4",
    "manifest": "manifest.json"
  }
}
```

前端动态3D展示优先读取表面时间序列数组；MP4/GIF 作为低成本演示和兼容性回退。

## 9. 产物下载

### `GET /v1/jobs/{job_id}/files/{file_path}`

要求：

- 必须阻止路径穿越，只允许访问该任务目录内部文件。
- 大文件应支持流式响应和 `Range` 请求。
- 不要在响应中暴露服务器绝对路径、检查点路径或被试身份信息。
- 任务产物建议保留 24 小时，业务后端可在对象存储长期保存。

## 10. 错误响应

统一格式：

```json
{
  "request_id": "f2ce...",
  "error": {
    "code": "INVALID_EEG_SHAPE",
    "message": "Expected [T,20,61,249], got [125,20,64,249]",
    "details": {
      "expected": [null, 20, 61, 249],
      "received": [125, 20, 64, 249]
    }
  }
}
```

| HTTP | 错误码 | 场景 |
|---|---|---|
| `400` | `INVALID_ARGUMENT` | 索引、步长或参数不合法 |
| `413` | `FILE_TOO_LARGE` | 超过上传限制 |
| `415` | `UNSUPPORTED_FILE_TYPE` | 文件扩展名或内容不支持 |
| `422` | `MISSING_EEG_DATASET` | H5 不含 `eeg` |
| `422` | `INVALID_EEG_SHAPE` | 通道数或维度错误 |
| `422` | `NON_FINITE_EEG` | 存在 NaN/Inf |
| `422` | `INVALID_TIME_AXIS` | 时间轴长度、顺序或数值错误 |
| `404` | `JOB_NOT_FOUND` | 任务不存在或已清理 |
| `409` | `MODEL_VERSION_MISMATCH` | 请求模型与服务模型不兼容 |
| `429` | `QUEUE_FULL` | GPU任务队列已满 |
| `500` | `INFERENCE_FAILED` | 模型推理失败 |
| `500` | `RENDER_FAILED` | 推理成功但渲染失败；应保留数值输出 |
| `503` | `MODEL_UNAVAILABLE` | 模型未加载或GPU不可用 |

## 11. 动态播放约定

- 模型每个输出体对应输入序列中的一个样本，不代表毫秒级实时 fMRI。
- NATVIEW 回放必须以 `sample_time_seconds` 对齐视频，不应只用前端固定计时器猜测。
- 若使用 `tr_seconds` 生成时间轴，前端时间为：

```text
time[i] = first_sample_seconds + i * tr_seconds
```

- 播放器应支持播放、暂停、拖动时间轴、倍速和当前预测时刻显示。
- 产品文案使用“预测 BOLD 响应”或“动态脑响应强度”，不要直接称为“兴奋度”。
- 若以后需要“兴奋度”，应增加独立的有监督脑区/情绪映射模型，并通过另一接口返回分数。

## 12. 性能与安全建议

- 动态序列使用异步任务，禁止让公网 HTTP 请求一直等待完整渲染结束。
- 模型在进程启动时加载一次，不要每个请求重复加载检查点。
- 推理按 batch 执行；batch size 从服务配置读取，并根据显存限制调整。
- H5 使用切片读取，避免完整文件和全部预测同时常驻内存。
- 上传限制第一版建议为 2 GB，最大时间点建议为 1,000；实际值由服务器容量确定。
- 文件名仅用于展示，不可直接拼接为服务器路径。
- H5/NPY 禁止反序列化对象；NumPy 必须使用 `allow_pickle=False`。
- 日志不得记录 EEG 数值、原始文件内容和被试标识，只记录请求ID、形状、耗时与错误码。
- EEG 属于敏感生物信号，应定义访问控制、传输加密、数据保留和删除策略。

## 13. 算法端交付清单

- [ ] 选定并冻结唯一生产检查点，而不是临时选择某个 fold。
- [ ] 提供 `model_id`、检查点 SHA-256 和代码 Git commit。
- [ ] 提供模型结构代码与严格加载测试。
- [ ] 提供检查点中的 `eeg_min/eeg_max`，并确认只来自训练集。
- [ ] 提供准确的 61 通道名称和固定排列顺序。
- [ ] 提供 MNI 参考 NIfTI、空间名称、仿射矩阵和脑掩膜。
- [ ] 提供单样本推理函数：`[20,61,249] -> [30,64,64]`。
- [ ] 提供批量推理函数：`[B,20,61,249] -> [B,30,64,64]`。
- [ ] 提供去标识化的最小测试 H5 和预期输出 manifest。
- [ ] 提供 CPU/GPU 环境、依赖版本和启动命令。
- [ ] 明确模型局限：预测结果不是临床诊断，也不是直接的兴奋度标签。

## 14. 后端实施清单

- [ ] 实现健康检查和模型信息接口。
- [ ] 实现单窗口同步预测接口。
- [ ] 实现动态序列异步任务、状态轮询和取消接口。
- [ ] 校验文件类型、H5键、dtype、形状、有限值和时间轴。
- [ ] 设置文件大小、序列长度、并发数和GPU队列上限。
- [ ] 使用幂等键避免重复创建长任务。
- [ ] 使用任务隔离目录并阻止路径穿越。
- [ ] 将预测与渲染错误分开处理；渲染失败时仍返回数值结果。
- [ ] 对产物设置清理周期，并提供用户主动删除能力。
- [ ] 前端进度只读取任务状态，不自行猜测完成比例。
- [ ] 前端按 `sample_time_seconds` 同步视频和脑图。
- [ ] 前端不得显示服务器绝对路径、检查点路径和被试标识。

## 15. 联调验收标准

1. `GET /health` 返回模型已加载及正确 `model_id`。
2. 合法单样本 `[20,61,249]` 返回 `[30,64,64]`，且全部为有限值。
3. 合法动态 H5 返回 `[T,30,64,64]`，输出时间点数量与输入一致。
4. 相同模型、相同输入、相同配置的重复预测在容差内一致。
5. `[20,64,249]`、错误 dtype、NaN/Inf、越界索引均返回明确的 `4xx` 错误。
6. H5 中 `sample_time_seconds` 长度必须等于 `T` 且严格递增。
7. 4D NIfTI 的空间维度为 `[64,64,30,T]`，时间轴与 manifest 一致。
8. 前端可播放、暂停和拖动时间轴，视频与预测时刻按时间戳同步。
9. 大任务不会阻塞健康检查或其他任务状态查询。
10. 任务过期后文件不可访问，日志中不包含 EEG 数值和被试身份信息。

## 16. 尚需算法端最终确认的配置

以下字段在部署前必须写入生产模型配置，不能由后端猜测：

```json
{
  "model_id": "natview-distilled-e2fnet-prod-v1",
  "checkpoint_sha256": "provided with each model release",
  "code_git_commit": "发布时写入",
  "channel_names_61": [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "Oz",
    "FC1", "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6", "TP9", "TP10",
    "POz", "F1", "F2", "C1", "C2", "P1", "P2", "AF3", "AF4", "FC3",
    "FC4", "CP3", "CP4", "PO3", "PO4", "F5", "F6", "C5", "C6", "P5",
    "P6", "AF7", "AF8", "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "Fpz", "CPz"
  ],
  "eeg_min": 0.00032175632077269256,
  "eeg_max": 4.044021129608154,
  "mni_reference": "mni_reference_64x64x30.nii.gz",
  "brain_mask": "待定",
  "default_tr_seconds": 2.1,
  "max_sequence_samples": 1000,
  "retention_hours": 24
}
```

最终生产策略已经固定：

1. 5折蒸馏模型最佳轮次为 `5/9/8/13/9`，中位数为9。
2. 最终模型使用完整 `processed_mni_distill` 开发集训练9轮，不再使用验证集选模。
3. EEG/teacher归一化在完整开发集上拟合并固化到最终检查点。
4. 最终发布包包含检查点、SHA-256、MNI参考图、服务配置和API实现。
5. 该生产检查点用于产品推理；5-fold指标仍用于报告模型泛化性能，二者用途不可混淆。

最终训练实况：22名开发被试、123个H5运行文件、14,499个样本。9轮总损失从`0.21984`下降到`0.06900`；最终检查点与参考图的SHA-256均记录在发布包`release_manifest.json`中。

## 17. 可运行实现

算法服务参考实现位于：

```text
production_service/api.py
production_service/inference.py
production_service/config.example.json
```

启动方式：

```bash
export E2FMRI_CONFIG=/path/to/service_config.json
uvicorn production_service.api:app --host 0.0.0.0 --port 8000
```

生产发布打包与冒烟测试：

```bash
python tool/package_production_release.py \
  --run-dir /path/to/final-training-run \
  --reference-nifti data/mni_reference_64x64x30.nii.gz \
  --service-dir production_service \
  --models-file models.py \
  --output-dir releases

python tool/smoke_test_production_service.py \
  --config releases/natview-distilled-e2fnet-prod-v1/service_config.json \
  --input-h5 data/processed_mni/sub-14_ses-02_task-monkey2_run-01.h5 \
  --samples 3
```

已完成端到端验收：

- `GET /health` 返回模型已加载且设备为CUDA。
- `GET /v1/model-info` 返回输入`[20,61,249]`和输出`[30,64,64]`。
- 动态接口对真实NATVIEW H5连续3个时间点返回`[3,30,64,64]`。
- 返回4D NIfTI、TDHW NumPy、时间戳和切片GIF下载路径。
