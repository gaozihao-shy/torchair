__all__ = []

from torchair.configs._option_base import MustExistedDumpConfigFile
from torchair.configs._option_base import NpuBaseConfig
from torchair._utils.error_code import pretty_error_msg


class _DataDumpConfigAcl(NpuBaseConfig):
    """Config for data dump in acl json"""

    @pretty_error_msg
    def __init__(self):
        self.acl_config_path = MustExistedDumpConfigFile("")
        super(_DataDumpConfigAcl, self).__init__()

    def as_dict(self):
        dump_option = {}
        if self.acl_config_path.value != "":
            dump_option['ge_dump_with_acl_config'] = self.acl_config_path.value
        return {}, dump_option
