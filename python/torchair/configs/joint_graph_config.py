from torchair.configs.option_base import OptionValue
from torchair.configs.option_base import NpuBaseConfig


class JointGraphConfig(NpuBaseConfig):
    """Config for joint graph mode"""

    def __init__(self):
        self.enable = OptionValue(False, [True, False])
        self.output_loss_index = OptionValue(0, None)

        super(JointGraphConfig, self).__init__()