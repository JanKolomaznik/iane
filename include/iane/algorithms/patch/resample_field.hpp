#pragma once

#include <iane/algorithms/patch/patch_match.hpp>
#include <iane/algorithms/patch/vote.hpp>

namespace iane::patch {
namespace detail {

// Map one fine query to its coarse parent and rescale the parent's candidates.
template<class TSpace, class TCoarse, class TFine>
struct resample_field_task {
	TSpace space;
	TCoarse coarse;
	TFine fine;
	math::vec2i coarse_extent;
	math::vec2i fine_extent;

	IANE_CUDA_HD_WARNING_DISABLE
	IANE_DECL_HYBRID void operator()(std::size_t aIndex) const
	{
		using entry_t = std::remove_cvref_t<decltype(fine[math::vec2i{}])>;
		const math::vec2i query{static_cast<int>(aIndex % static_cast<std::size_t>(fine_extent[0])),
			static_cast<int>(aIndex / static_cast<std::size_t>(fine_extent[0]))};
		const math::vec2i parent{
			static_cast<int>(static_cast<long long>(query[0]) * coarse_extent[0] / fine_extent[0]),
			static_cast<int>(static_cast<long long>(query[1]) * coarse_extent[1] / fine_extent[1])};
		const math::vec2f scale{static_cast<float>(fine_extent[0]) / coarse_extent[0],
			static_cast<float>(fine_extent[1]) / coarse_extent[1]};
		const auto source = coarse[parent];
		entry_t result;
		int slot = 0;
		for (int i = 0; i < entry_t::k && source.cost[i] < empty_cost; ++i) {
			const auto candidate = space.rescale(source.candidate[i], parent, query, scale);
			if (!space.contains(query, candidate) || result.holds(candidate)) {
				continue;
			}
			// Keep the coarse order. Costs belong to another level and are replaced by rescore.
			result.candidate[slot] = candidate;
			result.cost[slot] = source.cost[i];
			++slot;
		}
		fine[query] = result;
	}
};

} // namespace detail

/**
 * @brief Carry a field to a finer pyramid level.
 * @param aFineSpace Candidate space of the fine level.
 * @param aCoarse Readable field over the coarse query grid.
 * @param aFine Writable field over the fine query grid.
 * @return Backend completion handle.
 *
 * Each fine query takes the candidates of the coarse query that covers it,
 * mapped by the space's rescale(). Invalid and duplicate candidates are
 * dropped. The stored costs are the coarse costs, so call rescore() or run a
 * search with rescore enabled before relying on them.
 */
template<rescalable_space TSpace, concepts::ViewDomain TCoarse, concepts::ViewDomain TFine>
requires concepts::WritableView<TFine> && concepts::SameViewBackend<TCoarse, TFine>
auto resample_field(const TSpace& aFineSpace, TCoarse aCoarse, TFine aFine, view_policy<TFine> aPolicy = {})
{
	const auto coarse = detail::extent_of(aCoarse);
	const auto fine = detail::extent_of(aFine);
	if (coarse[0] <= 0 || coarse[1] <= 0) {
		if (fine[0] > 0 && fine[1] > 0) {
			throw std::invalid_argument("A nonempty fine field needs a nonempty coarse field");
		}
	}
	return detail::visit_pixels(fine,
		detail::resample_field_task<TSpace, TCoarse, TFine>{aFineSpace, aCoarse, aFine, coarse, fine},
		aPolicy);
}

} // namespace iane::patch
