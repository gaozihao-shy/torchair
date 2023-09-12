"""Construct CompilerConfig configuration"""

from torchair.configs.option_base import OptionValue
from torchair.configs.option_base import DeprecatedValue
from torchair.configs.option_base import NpuBaseConfig
from torchair.configs.aoe_config import AoeConfig
from torchair.configs.export_config import ExportConfig
from torchair.configs.debug_config import DebugConfig
from torchair.configs.joint_graph_config import JointGraphConfig


class CompilerConfig(NpuBaseConfig):
    """Set CompilerConfig configuration"""

    def __init__(self):
        self.debug = DebugConfig()

        self.aoe_config = AoeConfig()
        self.export_config = ExportConfig()
        self.jit_compile = OptionValue(False, [True, False])
        self.joint_graph_config = JointGraphConfig()

        super(CompilerConfig, self).__init__()
