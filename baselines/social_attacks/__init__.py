"""共享 SMIA 社交影子分支的 En_MIARS、En_MINER 攻击基线。"""

METHODS = ("en_miars", "en_miner")
IMPLEMENTATIONS = {name: f"{name}_smia_social_v1" for name in METHODS}
