#pragma once

#include <iane/algorithms/transform.hpp>
#include <iane/math/offset.hpp>

#include <concepts>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace iane {

namespace detail {

// Forward the source pixel unchanged for same-backend copies through transform.
struct copy_value {
	template<class TElement>
	IANE_DECL_HYBRID TElement&& operator()(TElement&& aValue) const { return static_cast<TElement&&>(aValue); }
};

// Host views over strided memory, whose pixels a copy can move as raw bytes.
template<class TSrc, class TDst>
concept raw_host_copy = requires(const TSrc& aSource, const TDst& aDestination) {
	{ aSource.pointer() };
	{ aSource.strides() } -> std::same_as<typename TSrc::extents_t>;
	{ aDestination.pointer() };
	{ aDestination.strides() } -> std::same_as<typename TDst::extents_t>;
} && std::same_as<std::remove_const_t<typename TSrc::value_type>, std::remove_const_t<typename TDst::value_type>> &&
	std::is_trivially_copyable_v<typename TDst::value_type>;

// Rows shorter than this copy faster pixel by pixel than through a memmove call.
inline constexpr std::size_t min_raw_row_bytes = 64;

// Copy each row with memmove when both views store the first axis contiguously.
// Return false without writing when a row is strided or short.
template<class TSrc, class TDst>
bool copy_contiguous_rows(const TSrc& aSource, const TDst& aDestination)
{
	using math::detail::axis;
	constexpr int dimension = TSrc::dimension;
	constexpr auto element_size = sizeof(typename TDst::value_type);
	const auto size = matching_dimensions(aSource, aDestination);
	const auto source_strides = aSource.strides();
	const auto destination_strides = aDestination.strides();
	if (static_cast<std::size_t>(axis(source_strides, 0)) != element_size ||
	    static_cast<std::size_t>(axis(destination_strides, 0)) != element_size) {
		return false;
	}
	if (math::detail::element_count<dimension>(size) == 0) {
		return true;
	}
	const auto row_bytes = static_cast<std::size_t>(axis(size, 0)) * element_size;
	if (row_bytes < min_raw_row_bytes) {
		return false;
	}
	const auto* source = reinterpret_cast<const char*>(aSource.pointer());
	auto* destination = reinterpret_cast<char*>(aDestination.pointer());
	typename TSrc::coord_t position{};
	do {
		// memmove keeps a copy onto exactly the same view defined.
		std::memmove(destination + math::offset_in_strided_memory(destination_strides, position),
			source + math::offset_in_strided_memory(source_strides, position), row_bytes);
	} while (math::detail::advance_row<dimension>(position, size));
	return true;
}

} // namespace detail

/**
 * @brief Materialize a readable host view into a writable host view.
 * @return An already-completed result.
 * @throws std::invalid_argument If the dimensions differ or are negative.
 * @pre Source storage must remain readable throughout the copy. Shifted
 * overlapping views are unsupported.
 *
 * A serial copy between memory views of the same trivially copyable pixel type
 * moves whole rows of at least 64 bytes as bytes when both views store the first
 * axis contiguously, as packed images and their subviews do. Other copies run
 * pixel by pixel.
 */
template<concepts::HostView TSrc, concepts::HostView TDst>
requires concepts::TransformViews<TSrc, TDst>
cpu_execution copy(TSrc aSource, TDst aDestination, cpu_policy aPolicy = {})
{
	if constexpr (detail::raw_host_copy<TSrc, TDst>) {
		if (aPolicy.threads == 1 && detail::copy_contiguous_rows(aSource, aDestination)) {
			return {};
		}
	}
	return transform(aSource, aDestination, detail::copy_value{}, aPolicy);
}

#if defined(__CUDACC__)
/**
 * @brief Enqueue materialization of a readable CUDA view on the given stream.
 * @return The execution handle for waiting on the submitted work.
 * @pre Source and destination storage must remain valid until completion.
 * Shifted overlapping views are unsupported.
 */
template<concepts::DeviceView TSrc, concepts::DeviceView TDst>
requires concepts::TransformViews<TSrc, TDst>
cuda_execution copy(TSrc aSource, TDst aDestination, cuda_policy aPolicy = {})
{
	return transform(aSource, aDestination, detail::copy_value{}, aPolicy);
}

/**
 * @brief Enqueue a host/device transfer with matching element types.
 * @return The execution handle for waiting on the transfer.
 * @pre Rows must contain contiguous elements. Both views must remain valid
 * until completion. CUDA may synchronize pageable host transfers internally.
 */
template<class TSrc, class TDst>
requires concepts::TransferViews<TSrc, TDst>
cuda_execution copy(TSrc aSource, TDst aDestination, cuda_policy aPolicy = {})
{
	const auto size = detail::matching_dimensions(aSource, aDestination);
	constexpr int dimension = TSrc::dimension;
	const auto count = math::detail::element_count<dimension>(size);
	if (count == 0) {
		return {aPolicy.stream};
	}
	constexpr auto element_size = sizeof(typename TSrc::value_type);
	const auto width = static_cast<std::size_t>(math::detail::axis(size, 0));
	if (count > std::numeric_limits<std::size_t>::max() / element_size) {
		throw std::overflow_error("CUDA transfer byte size overflows");
	}
	const auto row_bytes = width * element_size;
	const auto src_stride = aSource.strides();
	const auto dst_stride = aDestination.strides();
	if (math::detail::axis(src_stride, 0) != element_size ||
	    math::detail::axis(dst_stride, 0) != element_size) {
		throw std::invalid_argument("CUDA transfer requires contiguous elements within each row");
	}
	constexpr auto direction = concepts::HostView<TSrc> ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
	std::size_t packed_stride = element_size;
	bool packed = true;
	for (int i = 0; i < dimension; ++i) {
		packed &= static_cast<std::size_t>(math::detail::axis(src_stride, i)) == packed_stride &&
			static_cast<std::size_t>(math::detail::axis(dst_stride, i)) == packed_stride;
		packed_stride *= static_cast<std::size_t>(math::detail::axis(size, i));
	}
	if (packed) {
		detail::check_cuda(cudaMemcpyAsync(aDestination.pointer(), aSource.pointer(),
			count * element_size, direction, aPolicy.stream), "CUDA image transfer");
		return {aPolicy.stream};
	}
	if constexpr (dimension > 1) {
		if (src_stride[1] < 0 || dst_stride[1] < 0 ||
		    static_cast<std::size_t>(src_stride[1]) < row_bytes ||
		    static_cast<std::size_t>(dst_stride[1]) < row_bytes) {
			throw std::invalid_argument("CUDA transfer requires a valid row pitch");
		}
		const auto plane_count = width * size[1];
		auto* destination = reinterpret_cast<char*>(aDestination.pointer());
		const auto* source = reinterpret_cast<const char*>(aSource.pointer());
		for (std::size_t index = 0; index < count; index += plane_count) {
			const auto position = math::detail::coordinate_at<dimension, typename TSrc::coord_t>(index, size);
			detail::check_cuda(cudaMemcpy2DAsync(
				destination + math::offset_in_strided_memory(dst_stride, position), dst_stride[1],
				source + math::offset_in_strided_memory(src_stride, position), src_stride[1],
				row_bytes, size[1], direction, aPolicy.stream), "CUDA image transfer");
		}
	}
	return {aPolicy.stream};
}
#endif

} // namespace iane
