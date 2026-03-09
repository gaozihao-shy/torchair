#include <gtest/gtest.h>
#include "tng_status.h"

namespace tng {

class TngStatusTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(TngStatusTest, ErrorWithNullptr) {
  Status status = Status::Error(nullptr);
  EXPECT_FALSE(status.IsSuccess());
  EXPECT_STREQ(status.GetErrorMessage(), "Status is error and the message is nullptr");
}

TEST_F(TngStatusTest, ErrorWithValidFormat) {
  Status status = Status::Error("test error: %d, %s", 1024, "msg");
  EXPECT_FALSE(status.IsSuccess());
  EXPECT_STREQ(status.GetErrorMessage(), "test error: 1024, msg");
}

TEST_F(TngStatusTest, ErrorWithInvalidFormatFallback) {
  // Use an invalid placeholder to trigger a failure in CreateMessage
  Status status = Status::Error("Invalid placeholder %l", 1);
  EXPECT_FALSE(status.IsSuccess());
  EXPECT_STREQ(status.GetErrorMessage(), "Invalid placeholder %l");
}

}  // namespace tng
