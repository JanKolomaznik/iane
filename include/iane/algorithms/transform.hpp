#pragma once

#include <iane/algorithms/for_each.hpp>

namespace iane {
namespace detail {

// Read the source pixel and store the callback result at the same coordinate.
template<class TSource, class TFunction>
struct value_transform {
	TSource source;
	TFunction function;

	IANE_CUDA_HD_WARNING_DISABLE
	template<class TValue>
	IANE_DECL_HYBRID void operator()(TValue&& aDestination, const typename TSource::coord_t& aPosition)
	{
		static_cast<TValue&&>(aDestination) = function(source[aPosition]);
	}
};

// Pass the source pixel and its coordinate to the callback before storing the result.
template<class TSource, class TFunction>
struct position_transform {
	TSource source;
	TFunction function;

	IANE_CUDA_HD_WARNING_DISABLE
	template<class TValue>
	IANE_DECL_HYBRID void operator()(TValue&& aDestination, const typename TSource::coord_t& aPosition)
	{
		static_cast<TValue&&>(aDestination) = function(source[aPosition], aPosition);
	}
};

// Pass a read-only source neighborhood to the callback for each output pixel.
template<class TSource, class TFunction, class TBorder>
struct locator_transform {
	TSource source;
	TFunction function;
	[[no_unique_address]] TBorder border;

	IANE_CUDA_HD_WARNING_DISABLE
	template<class TValue>
	IANE_DECL_HYBRID void operator()(TValue&& aDestination, const typename TSource::coord_t& aPosition)
	{
		static_cast<TValue&&>(aDestination) = function(image_locator<TSource, TBorder>{source, aPosition, border});
	}
};

template<class TSrc, class TDst>
auto matching_dimensions(TSrc aSource, TDst aDestination)
{
	const auto size = aDestination.dimensions();
	const auto input = aSource.dimensions();
	for (int i = 0; i < TDst::dimension; ++i) {
		if (math::detail::axis(size, i) < 0 ||
		    math::detail::axis(input, i) != math::detail::axis(size, i)) {
			throw std::invalid_argument("Source and destination require matching nonnegative dimensions");
		}
	}
	return size;
}

} // namespace detail

/**
 * @brief Assign function(source_pixel) to each destination pixel.
 * @pre Shifted overlapping views are unsupported. CUDA views must remain
 * valid through completion and the callable must support device execution.
 */
template<class TSrc, class TDst, class TFunction>
requires concepts::TransformViews<TSrc, TDst>
auto transform(TSrc aSource, TDst aDestination, TFunction aFunction, view_policy<TDst> aPolicy = {})
{
	detail::matching_dimensions(aSource, aDestination);
	return for_each_position(aDestination, detail::value_transform<TSrc, TFunction>{aSource, aFunction}, aPolicy);
}

/// Assign function(source_pixel, position) at each coordinate. See transform for preconditions.
template<class TSrc, class TDst, class TFunction>
requires concepts::TransformViews<TSrc, TDst>
auto transform_position(TSrc aSource, TDst aDestination, TFunction aFunction, view_policy<TDst> aPolicy = {})
{
	detail::matching_dimensions(aSource, aDestination);
	return for_each_position(aDestination, detail::position_transform<TSrc, TFunction>{aSource, aFunction}, aPolicy);
}

/**
 * @brief Assign function(locator) to each output pixel using the supplied border rule.
 * @pre The destination must be disjoint from the entire readable source region,
 * including the surroundings of a bordered subview. CUDA views must remain
 * valid through completion and the callable must support device execution.
 * With unchecked, every offset must address the readable source region.
 */
template<class TSrc, class TDst, class TFunction, detail::locator_border TBorder = border_mode>
requires concepts::TransformViews<TSrc, TDst>
auto transform_locator(TSrc aSource, TDst aDestination, TFunction aFunction,
	TBorder aBorder = border_mode::clamp, view_policy<TDst> aPolicy = {})
{
	detail::matching_dimensions(aSource, aDestination);
	return for_each_position(aDestination,
		detail::locator_transform<TSrc, TFunction, TBorder>{aSource, aFunction, aBorder}, aPolicy);
}

} // namespace iane
