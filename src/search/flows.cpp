#include "search/flows.hpp"

namespace aig::search {
namespace {

constexpr const char* kFlows[] = {
    "w s8,2 wz s8,3z b s8,3 M4,0,1 w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 | F.4 "
    "M4,d+0,2n w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 F.8 M5,d-1,2tn w s8,2 wz s8,3z "
    "wz s8,3z b fz s8,3z wz s10,3 F.2 M5,d+0,2tn w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz "
    "s10,3 F1 M4,d-1,2n w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3",
    "M6,0,1t w s8,2 wz s8,3z b s8,3 M5,d+3,2t w s8,2 wz s8,3z b s8,3 M5,d+3,2t w s8,2 wz "
    "s8,3z b s8,3 M5,d+3,2t w s8,2 wz s8,3z b s8,3",
    "M4,a,1 w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 M5,a,2t w s8,2 wz s8,3z wz s8,3z b "
    "fz s8,3z wz s10,3 | F9 M4,a,2n w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 F1.5 "
    "M5,d+4,2tn w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 R M6,a,1tn w s8,2 wz s8,3z wz "
    "s8,3z b fz s8,3z wz s10,3 F1.2 M6,d+4,2tn w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3",
    "wk s8,3zk wzk s8,3zk b fzk s8,3zk wzk s10,3zk b | X M5,d+1,2tn wk s8,3zk wzk s8,3zk b "
    "fzk s8,3zk wzk s10,3zk b F9 M5,a,2tn wk s8,3zk wzk s8,3zk b fzk s8,3zk wzk s10,3zk b",
    "M4,0,1 w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 R M5,y.2,1t w s8,2 wz s8,3z wz "
    "s8,3z b fz s8,3z wz s10,3 R M5,y.5,1t w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 | "
    "F.2 M5,d+0,2tn w s8,2 wz s8,3z b s8,3 F.5 M5,d+0,2tn w s8,2 wz s8,3z b s8,3 F.35 "
    "M5,d+1,2tn w s8,2 wz s8,3z b s8,3 F.1 M5,d+0,2tn w s8,2 wz s8,3z b s8,3",
    "M6,0,1t M6,0,1t w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 wz s8,3z b fz s10,3z wz "
    "s8,3z wz s10,3",
    "M4,0,1 w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 | X M4,d+0,2n w s8,2 wz s8,3z wz "
    "s8,3z b fz s8,3z wz s10,3 X M5,d-1,2tn w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 X "
    "M5,d+1,2tn w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3",
    "w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 M5,a,2t w s8,2 wz s8,3z wz s8,3z b fz "
    "s8,3z wz s10,3 M5,d+0,2t w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3",
    "M4,0,1 wk s8,3zk wzk s8,3zk b fzk s8,3zk wzk s10,3zk b | X M5,d+0,2tn wk s8,3zk wzk "
    "s8,3zk b fzk s8,3zk wzk s10,3zk b F9 M5,a,2tn wk s8,3zk wzk s8,3zk b fzk s8,3zk wzk "
    "s10,3zk b",
    "M4,0,1 w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 M5,d+2,2t w s8,2 wz s8,3z wz s8,3z "
    "b fz s8,3z wz s10,3 M5,d-1,2t w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3",
    "M6,0,1t w s8,2 wz s8,3z b s8,3 M6,0,1t w s8,2 wz s8,3z b s8,3 | F0 M6,d-1,1tn w s8,2 "
    "wz s8,3z b s8,3 F.1 M6,d+0,2tn w s8,2 wz s8,3z b s8,3 F.15 M5,d-1,1tn w s8,2 wz s8,3z "
    "b s8,3",
    "M5,0,1t w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 wz s8,3z b fz s10,3z wz s8,3z wz "
    "s10,3",
    "M4,0,1 w s8,2 wz s8,3z b s8,3 R M5,y.35,1t w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz "
    "s10,3 R M5,y.7,1t w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3",
    "wk s8,3zk wzk s8,3zk b fzk s8,3zk wzk s10,3zk b M5,a,2t wk s8,3zk wzk s8,3zk b fzk "
    "s8,3zk wzk s10,3zk b | F9 M4,a,2n wk s8,3zk wzk s8,3zk b fzk s8,3zk wzk s10,3zk b F1.5 "
    "M5,d+4,2tn wk s8,3zk wzk s8,3zk b fzk s8,3zk wzk s10,3zk b R M6,a,1tn wk s8,3zk wzk "
    "s8,3zk b fzk s8,3zk wzk s10,3zk b F1.2 M6,d+4,2tn wk s8,3zk wzk s8,3zk b fzk s8,3zk "
    "wzk s10,3zk b",
    "w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 wz s8,3z b fz s10,3z wz s8,3z wz s10,3 w "
    "s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 wz s8,3z b fz s10,3z wz s8,3z wz s10,3",
    "w s8,2 wz s8,3z b s8,3 M6,0,1t w s8,2 wz s8,3z wz s8,3z b fz s8,3z wz s10,3 wz s8,3z b "
    "fz s10,3z wz s8,3z wz s10,3",
};

}  // namespace

std::span<const char* const> flows() { return kFlows; }

}  // namespace aig::search
