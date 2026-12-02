#pragma once

#include <iane/config.hpp>

#include <cstdint>

namespace iane::math {

/**
 * @brief Counter-based pseudo-random stream usable on host and device.
 *
 * A stream is keyed by up to four 32-bit values, for example a seed, an
 * iteration and a coordinate. Equal keys produce equal sequences on every
 * backend, independently of thread count or launch shape. The generator is a
 * PCG-style permuted congruential step. It is fast and well mixed for
 * randomized search, but it is not suitable for cryptography or statistics
 * that need long periods.
 */
class random_stream {
public:
	/// Create a stream from a key. Different keys give independent-looking sequences.
	IANE_DECL_HYBRID constexpr explicit random_stream(std::uint32_t aSeed, std::uint32_t aFirst = 0,
		std::uint32_t aSecond = 0, std::uint32_t aThird = 0)
		: mState(mix(mix(mix(mix(aSeed) ^ aFirst) ^ aSecond) ^ aThird)) {}

	/// Return the next uniformly distributed 32-bit value.
	IANE_DECL_HYBRID constexpr std::uint32_t next()
	{
		mState = mState * 747796405u + 2891336453u;
		return permute(mState);
	}

	/// Return a float uniformly distributed in [0, 1).
	IANE_DECL_HYBRID constexpr float uniform()
	{
		// 24 bits fit the float mantissa exactly, so the result never rounds up to one.
		return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f);
	}

	/**
	 * @brief Return an integer uniformly distributed in [aFirst, aLast].
	 * @pre aFirst <= aLast. The range is at most 2^32 - 1 values wide.
	 */
	IANE_DECL_HYBRID constexpr int uniform_int(int aFirst, int aLast)
	{
		const auto span = static_cast<std::uint64_t>(static_cast<std::int64_t>(aLast) - aFirst) + 1;
		// Multiply-shift maps 32 random bits to the span with a bias below span / 2^32.
		return static_cast<int>(aFirst + static_cast<std::int64_t>((next() * span) >> 32));
	}

private:
	IANE_DECL_HYBRID static constexpr std::uint32_t permute(std::uint32_t aState)
	{
		const std::uint32_t word = ((aState >> ((aState >> 28u) + 4u)) ^ aState) * 277803737u;
		return (word >> 22u) ^ word;
	}

	IANE_DECL_HYBRID static constexpr std::uint32_t mix(std::uint32_t aValue)
	{
		return permute(aValue * 747796405u + 2891336453u);
	}

	std::uint32_t mState;
};

} // namespace iane::math
