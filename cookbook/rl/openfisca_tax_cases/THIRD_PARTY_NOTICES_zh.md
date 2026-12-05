# 第三方依赖与许可证说明

## OpenFisca France

- 包名：`openfisca-france`
- 固定版本：`176.1.10`
- 许可证：AGPL-3.0
- 上游：https://github.com/openfisca/openfisca-france

本示例只在运行时作为可选依赖调用 OpenFisca France，不在 Twinkle 仓库中复制或再分发其源代码、规则数据或数据库。

`validation_data` 中保存的 `gate0-openfisca.json`、评测 JSON 和失败原因是固定版本规则的计算输出快照，仅用于复现验收实验。快照不包含规则 YAML、规则代码或数据库；再次分发这些计算输出前，使用者仍应自行复核 AGPL-3.0 义务。

## OpenFisca Core

- 包名：`openfisca-core`
- 固定版本：`44.7.1`
- 许可证：AGPL-3.0
- 上游：https://github.com/openfisca/openfisca-core

## 合规提示

AGPL-3.0 可能对通过网络提供修改版本服务的行为提出源代码提供义务。使用者应在部署、分发、修改规则或对外提供计算服务前咨询法务，并自行履行许可证义务。

将本环境合并到 Twinkle 发布流程时，应继续保持：

1. OpenFisca 为可选依赖，不进入 Twinkle 基础安装；
2. 不打包上游规则数据；
3. 在文档和发布说明中保留固定版本、许可证和上游链接；
4. 不把本示例描述为 OpenFisca 官方实现。
