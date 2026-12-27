// SPDX-License-Identifier: MIT
#include "forest_blocks.hpp"
#include <iostream>
#include <stdexcept>

int main() {
    using namespace block_forest;
    Model m({2,-1,0,1}, {{0,1,3},{1,2,-2},{1,3,1}}, 5);
    auto check = [&](int h, int j) {
        Model rebuilt({2,-1,h,1}, {{0,1,j},{1,2,-2},{1,3,1}}, 5);
        const auto s = m.solution();
        const auto score = 5 + 2*s[0] - s[1] + h*s[2] + s[3]
                         + j*s[0]*s[1] - 2*s[1]*s[2] + s[1]*s[3];
        if (score != m.value() || score != rebuilt.value() || s != rebuilt.solution())
            throw std::runtime_error("forest update mismatch");
        std::cout << score << '\n';
    };
    check(0, 3);
    m.update({{Kind::field,2,4},{Kind::edge,0,-3}});
    check(4, -3);
}
