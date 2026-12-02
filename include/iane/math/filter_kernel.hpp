#pragma once

#include <iane/config.hpp>

#include <cmath>
#include <concepts>

namespace iane {

namespace concepts {

/**
 * @brief Symmetric 1D reconstruction or smoothing kernel at unit scale.
 *
 * `support()` is the half width beyond which the weight is zero, in pixels at
 * unit scale. The call operator returns the unnormalized weight at a signed
 * distance in pixels. Both members are pure and callable on host and device.
 * Algorithms normalize the weights of each output sample, so kernels need not
 * integrate to one.
 *
 * The same kernel serves two operations:
 * - resize(kernel) changes the extent of an image of any rank. It knows the scale, so it
 *   widens the kernel by the shrink ratio and antialiases.
 * - make_interpolated_view(view, kernel) samples continuous positions for
 *   resample() and locators. It evaluates the kernel at unit width, which
 *   interpolates but does not antialias.
 */
template<class TKernel>
concept FilterKernel = std::copyable<TKernel> && requires(const TKernel& aKernel, float aDistance) {
	{ aKernel.support() } -> std::convertible_to<float>;
	{ aKernel(aDistance) } -> std::convertible_to<float>;
};

} // namespace concepts

/// Box of unit width: nearest sampling at unit scale and area-like averaging when shrinking.
struct box_kernel {
	IANE_DECL_HYBRID float support() const { return 0.5f; }

	/// One inside the open box, one half on its edges.
	IANE_DECL_HYBRID float operator()(float aDistance) const
	{
		const float distance = ::fabsf(aDistance);
		return distance < 0.5f ? 1.0f : (distance == 0.5f ? 0.5f : 0.0f);
	}
};

/// Tent: linear interpolation at unit scale, tent averaging when shrinking.
struct triangle_kernel {
	IANE_DECL_HYBRID float support() const { return 1.0f; }

	IANE_DECL_HYBRID float operator()(float aDistance) const
	{
		const float distance = ::fabsf(aDistance);
		return distance < 1.0f ? 1.0f - distance : 0.0f;
	}
};

/**
 * @brief Mitchell-Netravali cubic family with parameters B and C.
 *
 * Catmull-Rom (B = 0, C = 0.5) interpolates sample values and sharpens
 * slightly. Mitchell (B = C = 1/3) blurs slightly with less ringing. Values of
 * B other than zero do not interpolate.
 */
struct cubic_kernel {
	float b = 1.0f / 3.0f; ///< Blur parameter B.
	float c = 1.0f / 3.0f; ///< Ringing parameter C.

	/// Interpolating cubic with B = 0 and C = 0.5.
	static constexpr cubic_kernel catmull_rom() { return {0.0f, 0.5f}; }

	/// Mitchell-Netravali compromise with B = C = 1/3.
	static constexpr cubic_kernel mitchell() { return {1.0f / 3.0f, 1.0f / 3.0f}; }

	IANE_DECL_HYBRID float support() const { return 2.0f; }

	IANE_DECL_HYBRID float operator()(float aDistance) const
	{
		const float x = ::fabsf(aDistance);
		const float x2 = x * x, x3 = x2 * x;
		if (x < 1.0f) {
			return ((12 - 9 * b - 6 * c) * x3 + (-18 + 12 * b + 6 * c) * x2 + (6 - 2 * b)) / 6;
		}
		if (x < 2.0f) {
			return ((-b - 6 * c) * x3 + (6 * b + 30 * c) * x2 + (-12 * b - 48 * c) * x + (8 * b + 24 * c)) / 6;
		}
		return 0.0f;
	}
};

/// Windowed sinc with `lobes` lobes per side: sharp, interpolating, with slight ringing near edges.
struct lanczos_kernel {
	int lobes = 3; ///< Lobes per side, at least one.

	IANE_DECL_HYBRID float support() const { return static_cast<float>(lobes); }

	IANE_DECL_HYBRID float operator()(float aDistance) const
	{
		const float x = ::fabsf(aDistance);
		if (x >= lobes) {
			return 0.0f;
		}
		return sinc(x) * sinc(x / lobes);
	}

private:
	IANE_DECL_HYBRID static float sinc(float aValue)
	{
		if (aValue == 0.0f) {
			return 1.0f;
		}
		const float angle = 3.14159265358979f * aValue;
		return ::sinf(angle) / angle;
	}
};

/// Gaussian with standard deviation `sigma` pixels at unit scale, truncated at three sigma; it does not interpolate.
struct gaussian_kernel {
	float sigma = 0.5f; ///< Positive standard deviation in pixels at unit scale.

	IANE_DECL_HYBRID float support() const { return 3.0f * sigma; }

	IANE_DECL_HYBRID float operator()(float aDistance) const
	{
		const float x = aDistance / sigma;
		return x * x < 9.0f ? ::expf(-0.5f * x * x) : 0.0f;
	}
};

static_assert(concepts::FilterKernel<box_kernel> && concepts::FilterKernel<triangle_kernel> &&
	concepts::FilterKernel<cubic_kernel> && concepts::FilterKernel<lanczos_kernel> &&
	concepts::FilterKernel<gaussian_kernel>);

} // namespace iane
