// Compile with only the public vector header to verify its basic operator contract.
#include <iane/math/vector.hpp>

namespace {

constexpr iane::math::vector<int, 2> first{1, 2};
constexpr iane::math::vector<long, 2> equal{1, 2};
constexpr iane::math::vector<int, 2> larger{3, 4};
constexpr iane::math::vector<int, 2> crossing{0, 3};

static_assert(first == equal);
static_assert(!(first != equal));
static_assert(first != larger);
static_assert(!(first == larger));
static_assert(first < larger);
static_assert(first <= equal);
static_assert(larger >= first);
static_assert(!(first < equal));
static_assert(!(first < crossing));
static_assert(!(crossing < first));
static_assert(!(first <= crossing));
static_assert(!(first >= crossing));
static_assert(first + equal == iane::math::vector<long, 2>{2, 4});
static_assert(larger - first == iane::math::vector<int, 2>{2, 2});
static_assert(-first == iane::math::vector<int, 2>{-1, -2});
static_assert(3 * first == iane::math::vector<int, 2>{3, 6});
static_assert(first * 3 == 3 * first);

} // namespace
