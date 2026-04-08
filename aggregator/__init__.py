"""
aggregator 子包：API 聚合连接器节点
从 ComfyUI-Aggregator-Connector 合并而来
"""
from .nodes.config_node import Aggregator_APIConfig
from .nodes.chat_node import Aggregator_TextChat
from .nodes.image_generate_node import Aggregator_ImageGenerate
from .nodes.image_edit_node import Aggregator_ImageEdit
from .nodes.aliyun_outpaint_node import Aggregator_AliyunOutpainting
from .nodes.simple_config_node import Aggregator_SimpleConfig
from .nodes.image_understand_node import Aggregator_ImageUnderstand
from .nodes.video_generate_node import Aggregator_VideoGenerate

__all__ = [
    "Aggregator_APIConfig",
    "Aggregator_TextChat",
    "Aggregator_ImageGenerate",
    "Aggregator_ImageEdit",
    "Aggregator_AliyunOutpainting",
    "Aggregator_SimpleConfig",
    "Aggregator_ImageUnderstand",
    "Aggregator_VideoGenerate",
]
