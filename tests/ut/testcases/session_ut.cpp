#include <gtest/gtest.h>

#include "session.h"

using namespace tng;

class SessionTest : public ::testing::Test {
protected:
};

TEST_F(SessionTest, Initialize) {
    Session &instance = Session::GetInstance();
    std::map<std::string, std::string> options;
    const char *const device_id = "0";
    std::string option_key(ge::OPTION_EXEC_DEVICE_ID);
    std::string option_value(device_id);
    options[option_key] = option_value;
    auto status = instance.Initialize(options);
    ASSERT_TRUE(instance.IsSupportGeSessionLoadGraph());
    ASSERT_TRUE(instance.IsSupportGeSessionExecuteGraphWithStreamAsync());
    ASSERT_TRUE(status.IsSuccess());
}

TEST_F(SessionTest, FastLoadGraph) {
    Session &instance = Session::GetInstance();
    std::map<ge::AscendString, ge::AscendString> options;
    int a = 10;
    void *stream = &a;
    auto status = instance.FastLoadGraph(0, options, stream);
    ASSERT_TRUE(status.IsSuccess());
}

TEST_F(SessionTest, FastExecuteGraph) {
    Session &instance = Session::GetInstance();
    int a = 10;
    void *stream = &a;
    std::vector<gert::Tensor> inputs;
    std::vector<gert::Tensor> outputs;
    auto status = instance.FastExecuteGraph(0, inputs, outputs, stream);
    ASSERT_TRUE(status.IsSuccess());
}

TEST_F(SessionTest, Finalize) {
    Session &instance = Session::GetInstance();
    instance.Finalize();
    ASSERT_FALSE(instance.IsSupportGeSessionLoadGraph());
    ASSERT_FALSE(instance.IsSupportGeSessionExecuteGraphWithStreamAsync());
}
