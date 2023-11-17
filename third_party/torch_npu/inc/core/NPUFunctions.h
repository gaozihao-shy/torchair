#pragma once

#include <c10/core/Device.h>
#include <c10/macros/Macros.h>

#include "acl/acl.h"
#include "acl/acl_rt.h"

namespace c10_npu {

aclError AclrtGetDevice(int32_t *deviceId);

aclError AclrtSetDevice(c10::DeviceIndex device);

} // namespace c10_npu
