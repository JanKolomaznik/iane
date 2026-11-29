#pragma once

#include "sequence_cases.hpp"

#include <iane/algorithms/compact.hpp>
#include <iane/algorithms/transform.hpp>

namespace prepared_tests {

// Return the actual left neighbor, including when it lies outside the crop.
template<int tOffset>
struct neighborhood_value {
	template<iane::concepts::Locator TLocator>
	IANE_DECL_HYBRID int operator()(const TLocator& aLocator) const { return aLocator[tOffset]; }
};

// Select every third positive source value.
struct every_third {
	IANE_DECL_HYBRID bool operator()(int aValue, int) const { return (*this)(aValue); }
	IANE_DECL_HYBRID bool operator()(int aValue) const { return aValue % 3 == 0; }
};

// Save a picked value and its crop-local coordinate.
struct make_record {
	IANE_DECL_HYBRID iane::math::vec2i operator()(int aValue, int aPosition) const
	{
		return iane::math::vec2i{aPosition, aValue};
	}
};

template<class TSource, class TPolicy>
void check_record_compaction(TSource aFullSource, TPolicy aPolicy)
{
	using record_t = iane::math::vec2i;
	// More than 256 CUDA tiles, with an incomplete final tile.
	constexpr int width = 66002;
	const auto aSource = aFullSource.subview(0, width);
	constexpr int selected = width / 3;
	constexpr int capacity = selected + 2;
	const record_t sentinel{-1, -1};
	sequence_image<record_t, 1, TSource> records(2 * capacity);
	sequence_image<std::size_t, 1, TSource> count(1);
	iane::host_image<record_t, 1> actual(2 * capacity);
	iane::host_image<std::size_t, 1> total(1);

	using output_view_t = decltype(records.view());
	auto backing = records.view();
	auto strided = output_view_t{backing.pointer(), capacity, 2 * backing.strides()};
	auto output = iane::collection_output{strided, count.view()};
	auto exec = iane::make_execution_context(aPolicy);
	auto operation = exec.prepare(iane::compact_transform_position(every_third{}, make_record{}), aSource, output);
	iane::copy(iane::constant_view(backing, sentinel), backing, aPolicy);
	exec.run(operation, aSource, output);
	iane::copy(records.const_view(), actual.view(), aPolicy);
	iane::copy(count.const_view(), total.view(), aPolicy).wait();
	BOOST_TEST(total.view()[0] == selected);
	bool matches = true;
	for (int i = 0; i < capacity; ++i) {
		const auto expected = i < selected ? record_t{3 * (i + 1) - 1, 3 * (i + 1)} : sentinel;
		const auto record = actual.view()[2 * i];
		const auto gap = actual.view()[2 * i + 1];
		matches &= record[0] == expected[0] && record[1] == expected[1] && gap[0] == -1 && gap[1] == -1;
	}
	BOOST_TEST(matches);

	const auto changed_source = aFullSource.subview(1, width);
	output.records = strided.subview(0, 3);
	iane::copy(iane::constant_view(backing, sentinel), backing, aPolicy);
	exec.run(operation, changed_source, output);
	iane::copy(records.const_view(), actual.view(), aPolicy);
	iane::copy(count.const_view(), total.view(), aPolicy).wait();
	BOOST_TEST(total.view()[0] == (width + 1) / 3);
	for (int i = 0; i < 3; ++i) {
		BOOST_TEST(actual.view()[2 * i][0] == 3 * (i + 1) - 2);
		BOOST_TEST(actual.view()[2 * i][1] == 3 * (i + 1));
	}
	BOOST_TEST(actual.view()[6][0] == -1);

	output.records = strided.subview(0, 0);
	exec.run(operation, aSource, output);
	iane::copy(count.const_view(), total.view(), aPolicy).wait();
	BOOST_TEST(total.view()[0] == selected);

	const auto empty = aSource.subview(0, 0);
	auto empty_operation = exec.prepare(iane::compact_transform(every_third{},
		[] IANE_DECL_HYBRID (int aValue) { return record_t{0, aValue}; }), empty, output);
	exec.run(empty_operation, empty, output);
	iane::copy(count.const_view(), total.view(), aPolicy).wait();
	BOOST_TEST(total.view()[0] == 0u);
}

template<class TSource, class TDestination, class TPolicy>
void check_bordered_compaction(TSource aSource, TDestination aDestination, TPolicy aPolicy)
{
	const auto crop = iane::bordered_subview(aSource, 2, 4);
	const auto nested = iane::bordered_subview(crop, 1, 3);
	const auto ordinary = iane::bordered_subview(aSource.subview(2, 4), 1, 3);
	const auto empty = iane::bordered_subview(crop, 4, 0);
	BOOST_TEST(nested.readable_origin() == -3);
	BOOST_TEST(ordinary.readable_origin() == -1);
	BOOST_TEST(empty.dimensions() == 0);
	BOOST_CHECK_THROW(iane::bordered_subview(crop, 3, 2), std::invalid_argument);

	iane::transform_locator(nested, aDestination.subview(0, 3), neighborhood_value<-1>{}, iane::unchecked,
		aPolicy);
	iane::transform_locator(ordinary, aDestination.subview(3, 3),
		neighborhood_value<-2>{}, iane::border_mode::zero,
		aPolicy);
	iane::transform_locator(nested, aDestination.subview(6, 3),
		neighborhood_value<-4>{}, iane::border_mode::clamp,
		aPolicy);

	sequence_image<std::size_t, 1, TSource> count(1);
	iane::host_image<std::size_t, 1> total(1);
	auto exec = iane::make_execution_context(aPolicy);
	const auto output = iane::collection_output{aDestination.subview(9, 2), count.view()};
	using locator_t = iane::image_locator<decltype(iane::bordered_subview(crop, 1, 3)), iane::unchecked_t>;
	auto operation = exec.prepare(iane::compact_transform_locator(
		[] IANE_DECL_HYBRID (const locator_t& aLocator) { return aLocator[-2] % 2 == 0; },
		[] IANE_DECL_HYBRID (const locator_t& aLocator) { return aLocator.position(); }, iane::unchecked),
		nested, output);
	exec.run(operation, nested, output);
	iane::copy(count.const_view(), total.view(), aPolicy).wait();
	BOOST_TEST(total.view()[0] == 2u);
}

inline void check_record_algorithms(iane::backend aBackend)
{
	iane::host_image<int, 1> input(66003);
	iane::host_image<int, 1> results(11);
	for (int i = 0; i < input.dimensions(); ++i) {
		input.view()[i] = i + 1;
	}
	iane::run_on(iane::run_options{.backend = aBackend}, input.const_view(), results.view(),
		[](auto aSource, auto aDestination, auto aExecution) {
			iane::view_policy<decltype(aSource)> policy = aExecution;
			if constexpr (iane::concepts::HostView<decltype(aSource)>) {
				policy = {.threads = 4, .grain_size = 251};
			}
			check_record_compaction(aSource, policy);
			check_bordered_compaction(aSource.subview(0, 8), aDestination, policy);
			return aExecution;
		});
	const int expected[]{3, 4, 5, 0, 3, 4, 1, 1, 2, 0, 2};
	for (int i = 0; i < 11; ++i) {
		BOOST_TEST(results.view()[i] == expected[i]);
	}
}

} // namespace prepared_tests
