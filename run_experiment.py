"""SMIA-main统一实验平台的唯一公开入口。

该入口只负责进入MIA内部编排引擎；所有数据集、推荐器、防御、Our-MIA和SMIA参数
均由同一套配置解析，避免继续维护多个一键脚本。
"""

from MIA.run_mia_pipeline import main


if __name__ == "__main__":
    main()
