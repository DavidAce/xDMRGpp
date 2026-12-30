#include "debug/exceptions.h"
#include "io/fmt_custom.h"
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static void check(std::string_view actual, std::string_view expected) {
    if(actual != expected) throw std::runtime_error(fmt::format("Expected '{}' but got '{}'", expected, actual));
}

int main() {
    long              bond = 42;
    const std::string name = "bond";
    check(fmw::format("{} {} {} {:.2f}", name, bond, "energy", 1.25), "bond 42 energy 1.25");
    check(fmw::format("{}", std::vector<int>{1, 2}), "[1, 2]");
    check(fmw::format("{} {}", std::optional<int>{7}, std::optional<int>{}), "optional(7) none");

    const except::runtime_error error("{} {} at {}", name, bond, std::filesystem::path{"run.h5"});
    check(error.what(), "bond 42 at run.h5");
    check(except::logic_error("sites {}", std::vector<int>{2, 4}).what(), "sites [2, 4]");
    check(except::range_error("limit {:.1f}", 3.5).what(), "limit 3.5");
}
